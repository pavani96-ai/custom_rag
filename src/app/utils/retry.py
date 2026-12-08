"""Retry provider calls that fail for passing reasons: rate limits, server errors, timeouts.

Other errors (bad request, permission or billing denied) are raised at once; retrying them only
spends time.
"""

import random
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
import requests

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
T = TypeVar("T")


def retryable(error: Exception) -> bool:
    """Return whether the error is a rate limit, a server error, or a network timeout.

    LlamaIndex's Jina reranker raises a plain RuntimeError carrying Jina's "rate limit" detail
    on HTTP 429, and its requests session raises requests' own timeouts and connection errors.
    """
    if isinstance(error, httpx.TimeoutException | httpx.NetworkError):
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
