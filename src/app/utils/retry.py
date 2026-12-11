"""Retry provider calls that fail for passing reasons: rate limits, server errors, timeouts.

Other errors (bad request, permission or billing denied) are raised at once; retrying them only
spends time.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import aiohttp
import httpx
import requests
from google.auth.exceptions import TransportError

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
T = TypeVar("T")


def retryable(error: Exception) -> bool:
    """Return whether the error is a rate limit, a server error, or a network timeout.

    Provider SDK errors carry the HTTP status as `code` or `status_code`. A call past its timeout
    raises httpx's or aiohttp's timeout, or a plain TimeoutError from the async Gemini client. A
    dropped or cut connection (httpx.TransportError, such as RemoteProtocolError) is retried too,
    and so is a failed Google credentials refresh (google.auth TransportError).
    """
    if isinstance(error, TimeoutError | httpx.TransportError | TransportError):
        return True
    if isinstance(error, aiohttp.ServerTimeoutError | aiohttp.ClientConnectionError):
        return True
    if isinstance(error, requests.Timeout | requests.ConnectionError):
        return True
    if isinstance(error, RuntimeError) and "rate limit" in str(error).lower():
        return True
    status = getattr(error, "code", None) or getattr(error, "status_code", None)
    return status in RETRY_STATUS


def with_backoff(
    call: Callable[[], T], attempts: int, base_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[Exception], None] | None = None,
) -> T:
    """Run the call, retrying retryable errors with jittered exponential backoff.

    on_retry, when given, sees each error that is about to be retried (for metrics and logs).
    """
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:
            if attempt == attempts or not retryable(error):
                raise
            if on_retry is not None:
                on_retry(error)
            sleep(base_seconds * 2 ** (attempt - 1) * (1 + random.random()))
    raise AssertionError("attempts must be at least 1")


async def awith_backoff(
    call: Callable[[], Awaitable[T]], attempts: int, base_seconds: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_retry: Callable[[Exception], None] | None = None,
) -> T:
    """Await the call, retrying retryable errors with jittered exponential backoff.

    The async twin of with_backoff: same rules, but the wait is awaited, so other requests keep
    running. on_retry, when given, sees each error that is about to be retried.
    """
    for attempt in range(1, attempts + 1):
        try:
            return await call()
        except Exception as error:
            if attempt == attempts or not retryable(error):
                raise
            if on_retry is not None:
                on_retry(error)
            await sleep(base_seconds * 2 ** (attempt - 1) * (1 + random.random()))
    raise AssertionError("attempts must be at least 1")
