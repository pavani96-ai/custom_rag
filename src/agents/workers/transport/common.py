"""Pieces both clients use: fixed messages, the call timeout, and the trace headers."""

import httpx
from opentelemetry import propagate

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
