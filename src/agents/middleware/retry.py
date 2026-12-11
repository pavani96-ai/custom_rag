"""Retry rules for external calls: which failures to retry and how long to wait.

Only failures where the request was not processed (429, 503, connect errors) are retried for
every call. A timeout is retried only for read-only calls, since the server may have acted.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from agents.exceptions import WorkerUnreachableError
from app.observability.logs import get_logger

RETRYABLE_STATUS = frozenset({429, 503})

Sleep = Callable[[float], Awaitable[None]]
Send = Callable[[], Awaitable[httpx.Response]]

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    """How many attempts to make and how the wait grows between them."""

    max_attempts: int
    initial_seconds: float
    max_seconds: float

    def backoff_seconds(self, attempt: int) -> float:
        """Return the wait after the given failed attempt (1-based): doubling, capped."""
        return min(self.initial_seconds * 2.0 ** (attempt - 1), self.max_seconds)

    def wait_seconds(self, attempt: int, response: httpx.Response | None) -> float:
        """Return the wait before the next attempt, honoring Retry-After within the cap."""
        retry_after = retry_after_seconds(response) if response is not None else None
        if retry_after is None:
            return self.backoff_seconds(attempt)
        return min(retry_after, self.max_seconds)


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Return the Retry-After header as seconds (number or HTTP date), or None."""
    value = response.headers.get("retry-after")
    if not value:
        return None
    if value.strip().isdigit():
        return float(value)
    return _seconds_until(value)


def _seconds_until(http_date: str) -> float | None:
    """Return seconds from now until an HTTP date, never negative; None if unparseable."""
    try:
        moment = parsedate_to_datetime(http_date)
    except (TypeError, ValueError):
        return None
    return max((moment - datetime.now(UTC)).total_seconds(), 0.0)


def should_retry_error(error: httpx.TransportError, idempotent: bool) -> bool:
    """Return True when a transport error may be retried for this kind of call."""
    if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
        return True  # the request never reached the server
    return idempotent and isinstance(error, httpx.TimeoutException)


async def send_with_retries(
    send: Send, policy: RetryPolicy, sleep: Sleep, *, idempotent: bool, service: str,
    operation: str,
) -> httpx.Response:
    """Send until a non-retryable response or the attempt cap; return the last response.

    A transport error that may not be retried, or that happens on the last attempt, is
    raised for the caller to turn into its own error. Each wait is logged with its reason.
    """
    for attempt in range(1, policy.max_attempts + 1):
        is_last = attempt == policy.max_attempts
        try:
            response = await send()
        except httpx.TransportError as error:
            if is_last or not should_retry_error(error, idempotent):
                raise
            await _wait(policy, sleep, attempt, None, type(error).__name__, service, operation)
            continue
        if response.status_code not in RETRYABLE_STATUS or is_last:
            return response
        await response.aclose()
        reason = str(response.status_code)
        await _wait(policy, sleep, attempt, response, reason, service, operation)
    raise AssertionError("unreachable: the last attempt returns or raises")


async def _wait(
    policy: RetryPolicy, sleep: Sleep, attempt: int, response: httpx.Response | None, reason: str,
    service: str, operation: str,
) -> None:
    """Log the retry and sleep for the policy's wait."""
    wait = policy.wait_seconds(attempt, response)
    logger.warning(
        "external_retry",
        service=service,
        operation=operation,
        attempt=attempt,
        reason=reason,
        wait_seconds=wait,
    )
    await sleep(wait)


async def retry_unreached[T](
    call: Callable[[], Awaitable[T]], policy: RetryPolicy, sleep: Sleep, *, service: str,
    operation: str,
) -> T:
    """Await the call again while it raises WorkerUnreachableError, up to the attempt cap.

    Only a call that never connected is repeated, so it is safe for any skill. Any other error,
    and the last attempt's, is raised as it is. Each wait is logged with its reason.
    """
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await call()
        except WorkerUnreachableError:
            if attempt == policy.max_attempts:
                raise
            await _wait(policy, sleep, attempt, None, "unreachable", service, operation)
    raise AssertionError("unreachable: the last attempt returns or raises")
