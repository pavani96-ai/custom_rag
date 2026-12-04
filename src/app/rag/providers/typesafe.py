"""Build the TypeSafe AI client that makes routing decisions.

The router only picks a route with this client. It never writes query text. Without an API key,
no client is built and the router falls back to document search.
"""

from typesafe_sdk import TypeSafeClient

from app.config.settings import Settings


def build_decision_client(settings: Settings) -> TypeSafeClient | None:
    """Return a client for the decision model, or None when no API key is configured."""
    key = settings.typesafe_api_key.get_secret_value().strip()
    if not key:
        return None
    return TypeSafeClient(
        api_key=key,
        model=settings.typesafe_router_model,
        timeout=settings.generation_timeout_ms / 1000,
    )
