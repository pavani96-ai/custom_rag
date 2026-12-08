"""Provider call retries: passing errors are retried with backoff, others are raised at once."""

import httpx
import pytest
import requests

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


@pytest.mark.parametrize(
    "error", [ProviderError(429), ProviderError(503), httpx.ReadTimeout("slow")]
)
def test_passing_errors_are_retried(error: Exception) -> None:
    """Rate limits, server errors, and timeouts are retried until the call answers."""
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


def test_gives_up_after_the_last_attempt() -> None:
    """Persistent 429s are raised after the given number of attempts."""
    calls, call = flaky([ProviderError(429)] * 4)
    with pytest.raises(ProviderError):
        retry.with_backoff(call, 4, 1.0, sleep=lambda _: None)
    assert len(calls) == 4


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Rate limit exceeded: 100000 tokens per minute"),
        requests.ConnectionError("reset"),
        requests.Timeout("slow"),
    ],
)
def test_jina_rate_limits_and_requests_network_errors_are_retried(error: Exception) -> None:
    """Jina's reranker raises a RuntimeError with "rate limit" on 429; requests raises its own."""
    calls, call = flaky([error])
    seen: list[Exception] = []
    result = retry.with_backoff(call, 3, 1.0, sleep=lambda _: None, on_retry=seen.append)
    assert result == "ok"
    assert len(calls) == 2 and seen == [error]


def test_other_runtime_errors_are_not_retried() -> None:
    """A RuntimeError that is not a rate limit (a bad request detail) is raised at once."""
    calls, call = flaky([RuntimeError("Invalid model")])
    with pytest.raises(RuntimeError):
        retry.with_backoff(call, 3, 1.0, sleep=lambda _: None)
    assert len(calls) == 1
