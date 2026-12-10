"""Builds the RAG HTTP client. The only agent code that checks the app mode."""

import functools

import httpx

from agents.middleware.retry import RetryPolicy
from agents.retrieval.auth import (
    GoogleIdTokenProvider,
    NoToken,
    TokenProvider,
    UserTokenFirst,
    impersonated_id_token_credentials,
)
from agents.retrieval.client import RagClient
from app.config.settings import Settings


def build_rag_client(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> RagClient:
    """Return a RAG client with timeouts, retries, and the auth that fits the app mode.

    A request that carries a user token (the gateway) sends that token; any other call sends the
    service identity of the app mode.

    transport replaces the network layer; tests pass a mock.
    """
    timeout = httpx.Timeout(
        settings.rag_read_timeout_seconds, connect=settings.rag_connect_timeout_seconds
    )
    http = httpx.AsyncClient(
        base_url=str(settings.rag_base_url), timeout=timeout, transport=transport
    )
    return RagClient(http, retry_policy(settings), UserTokenFirst(token_provider(settings)))


def retry_policy(settings: Settings) -> RetryPolicy:
    """Return the RAG retry policy from settings."""
    return RetryPolicy(
        max_attempts=settings.rag_max_attempts,
        initial_seconds=settings.rag_backoff_initial_seconds,
        max_seconds=settings.rag_backoff_max_seconds,
    )


def token_provider(settings: Settings) -> TokenProvider:
    """Return no token locally, and an impersonated Google ID token in cloud mode."""
    if not settings.is_cloud:
        return NoToken()
    if not settings.rag_id_token_audience or not settings.rag_service_account:
        raise ValueError(
            "Cloud mode needs RAG_ID_TOKEN_AUDIENCE and RAG_SERVICE_ACCOUNT to call the RAG."
        )
    build = functools.partial(
        impersonated_id_token_credentials,
        settings.rag_id_token_audience,
        settings.rag_service_account,
    )
    return GoogleIdTokenProvider(build)
