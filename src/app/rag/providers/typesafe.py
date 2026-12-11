"""Build the TypeSafe AI client that makes routing decisions.

The router only picks a route with this client. It never writes query text. Without an API key,
no client is built and the question fails with 503 (never document search). A busy router is
retried by the SDK's own retry policy, set from ROUTER_MAX_RETRIES and the backoff settings.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

from app.config.settings import Settings


def _retry_policy(settings: Settings) -> RetryPolicy:
    """Return the SDK's retry policy for a busy router, from the ROUTER_* settings."""
    return RetryPolicy(
        max_retries=settings.router_max_retries,
        backoff_initial=settings.router_backoff_initial_s,
        backoff_max=settings.router_backoff_max_s,
    )


@asynccontextmanager
async def open_decision_client(settings: Settings) -> AsyncIterator[AsyncTypeSafeClient | None]:
    """Open an async decision client for the block and close it; None without an API key."""
    limit_s = settings.generation_timeout_ms / 1000
    async with _open(settings, limit_s, _retry_policy(settings)) as client:
        yield client


@asynccontextmanager
async def open_rail_client(settings: Settings) -> AsyncIterator[AsyncTypeSafeClient | None]:
    """Open the answer rail's client: a short timeout and no retries, so a busy TypeSafe never
    delays an answer (the rail fails open). None without an API key."""
    async with _open(settings, settings.guardrails_timeout_s, RetryPolicy(max_retries=0)) as client:
        yield client


@asynccontextmanager
async def _open(
    settings: Settings, limit_s: float, retry: RetryPolicy
) -> AsyncIterator[AsyncTypeSafeClient | None]:
    """Build the client with this time limit and retry policy, and close it afterwards."""
    key = settings.typesafe_api_key.get_secret_value().strip()
    if not key:
        yield None
        return
    client = AsyncTypeSafeClient(
        api_key=key, model=settings.typesafe_router_model, timeout=limit_s, retry=retry
    )
    try:
        yield client
    finally:
        await client.aclose()
