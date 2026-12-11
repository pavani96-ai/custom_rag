"""Pieces both clients use: fixed messages, the call timeout, and the trace headers."""

import httpx
from opentelemetry import propagate

from agents.exceptions import WorkerError, WorkerUnreachableError
from agents.middleware.retry import RetryPolicy
from app.config.settings import Settings

BEARER = "Bearer {token}"
UNREACHABLE = "The {worker} worker did not answer."
TIMED_OUT = "The {worker} worker did not answer within {seconds:g} s."
REFUSED = "The {worker} worker refused the {skill} task."


def timeout_for(seconds: float, settings: Settings) -> httpx.Timeout:
    """Return an httpx timeout: the call's own limit, with a short limit to connect."""
    return httpx.Timeout(seconds, connect=settings.agent_worker_connect_timeout_seconds)


def trace_headers() -> dict[str, str]:
    """Return the headers that carry the current trace context to the worker."""
    headers: dict[str, str] = {}
    propagate.inject(headers)
    return headers


def worker_retry_policy(settings: Settings) -> RetryPolicy:
    """Return the policy for calls that could not connect to a worker, from settings."""
    return RetryPolicy(
        max_attempts=settings.agent_worker_max_attempts,
        initial_seconds=settings.agent_worker_backoff_initial_seconds,
        max_seconds=settings.agent_worker_backoff_max_seconds,
    )


def never_arrived(exc: BaseException) -> bool:
    """True when the failure is a refused or timed-out connection: the request never arrived.

    The MCP client reports its errors inside an ExceptionGroup, and the A2A client wraps them, so
    every member and cause is checked.
    """
    if isinstance(exc, BaseExceptionGroup):
        return all(never_arrived(inner) for inner in exc.exceptions)
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
        return True
    if isinstance(exc, ConnectionRefusedError):
        return True
    return exc.__cause__ is not None and never_arrived(exc.__cause__)


def unreachable(worker: str, exc: BaseException) -> WorkerError:
    """Return the error for a worker that did not answer: repeatable if it never connected."""
    error = WorkerUnreachableError if never_arrived(exc) else WorkerError
    return error(UNREACHABLE.format(worker=worker))
