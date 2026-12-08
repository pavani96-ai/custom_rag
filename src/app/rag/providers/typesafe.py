"""Build the TypeSafe AI client that makes routing decisions.

The router only picks a route with this client. It never writes query text. Without an API key,
no client is built and the question fails with 503 (never document search). A busy router is
retried by the SDK's own retry policy, set from ROUTER_MAX_RETRIES and the backoff settings.
"""

from typesafe_sdk import RetryPolicy, TypeSafeClient

from app.config.settings import Settings


def build_decision_client(settings: Settings) -> TypeSafeClient | None:
    """Return a client for the decision model, or None when no API key is configured."""
    key = settings.typesafe_api_key.get_secret_value().strip()
    if not key:
        return None
    retry = RetryPolicy(
        max_retries=settings.router_max_retries,
        backoff_initial=settings.router_backoff_initial_s,
        backoff_max=settings.router_backoff_max_s,
    )
    return TypeSafeClient(
        api_key=key, model=settings.typesafe_router_model,
        timeout=settings.generation_timeout_ms / 1000, retry=retry,
    )
