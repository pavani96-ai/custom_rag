"""Provider call retries: passing errors are retried with backoff, others are raised at once."""

import httpx
import pytest
from google.auth.exceptions import TransportError

from app.utils import retry


class ProviderError(Exception):
    """A provider error with an HTTP status."""

    def __init__(self, code: int) -> None:
        """Keep the status code."""
        super().__init__(f"status {code}")
        self.code = code


def flaky(errors: list[Exception]) -> tuple[list[int], object]:
    """Return a call counter and a call that raises the queued errors, then answers."""
    calls: list[int] = []

    def call() -> str:
        """Raise the next queued error, else answer."""
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return "ok"

    return calls, call


PASSING_ERRORS_ARE_RETRIED_CASES = [
    ProviderError(429), ProviderError(503), httpx.ReadTimeout("slow"), TimeoutError(),
    httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    TransportError("credentials refresh failed"),
]


def test_passing_errors_are_retried() -> None:
    """Rate limits, server errors, and timeouts are retried until the call answers."""
    for error in PASSING_ERRORS_ARE_RETRIED_CASES:
        calls, call = flaky([error])
        waits: list[float] = []
        assert retry.with_backoff(call, 3, 1.0, sleep=waits.append) == "ok"
        assert len(calls) == 2 and len(waits) == 1


def test_billing_and_permission_errors_are_not_retried() -> None:
    """A 403 (billing or permission) is raised at once, with no wait."""
    calls, call = flaky([ProviderError(403)])
    waits: list[float] = []
    with pytest.raises(ProviderError):
        retry.with_backoff(call, 5, 1.0, sleep=waits.append)
    assert len(calls) == 1 and waits == []


def aflaky(errors: list[Exception]) -> tuple[list[int], object]:
    """Return a call counter and an async call that raises the queued errors, then answers."""
    calls: list[int] = []

    async def call() -> str:
        """Raise the next queued error, else answer."""
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return "ok"

    return calls, call


@pytest.mark.anyio
async def test_async_gives_up_after_the_last_attempt_and_reports_each_retry() -> None:
    """Persistent 429s are raised after the given attempts; on_retry sees each retried error."""
    calls, call = aflaky([ProviderError(429)] * 4)
    seen: list[Exception] = []

    async def sleep(seconds: float) -> None:
        """Do not wait."""

    with pytest.raises(ProviderError):
        await retry.awith_backoff(call, 4, 1.0, sleep=sleep, on_retry=seen.append)
    assert len(calls) == 4 and len(seen) == 3
