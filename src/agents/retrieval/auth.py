"""Bearer tokens for the RAG. Locally there is none; in cloud mode it is a Google ID token.

Cloud flow (docs/architecture.md, "QueryMesh agents" > "Service auth"): on GKE the agent pod's
Kubernetes service account is bound to a Google service account (Workload Identity), so
google.auth.default() returns its credentials. Those impersonate the RAG caller service account
(RAG_SERVICE_ACCOUNT), which mints an ID token whose audience is the RAG's Google OAuth client
ID (RAG_ID_TOKEN_AUDIENCE, the audience the RAG verifies).
"""

import asyncio
from collections.abc import Callable
from typing import Protocol

import google.auth
from google.auth import impersonated_credentials
from google.auth.transport.requests import Request

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class TokenProvider(Protocol):
    """Gives the bearer token for the next RAG call, or None when no token is sent."""

    async def token(self) -> str | None:
        """Return the token to send, refreshing it when needed."""
        ...


class IdTokenCredentials(Protocol):
    """The part of google-auth's ID token credentials the provider uses."""

    token: str | None

    @property
    def valid(self) -> bool:
        """True while the token exists and has not expired."""
        ...

    def refresh(self, request: Request) -> None:
        """Fetch a new token."""
        ...


class NoToken:
    """Local mode: the RAG acts as its dev user, so no token is sent."""

    async def token(self) -> str | None:
        """Return None: no Authorization header."""
        return None


class GoogleIdTokenProvider:
    """Cloud mode: a cached Google ID token, refreshed off the event loop when it expires."""

    def __init__(self, build_credentials: Callable[[], IdTokenCredentials]) -> None:
        """Keep the credentials builder; tests pass a fake."""
        self._build_credentials = build_credentials
        self._credentials: IdTokenCredentials | None = None
        self._lock = asyncio.Lock()

    async def token(self) -> str:
        """Return a valid ID token, refreshing it at most once at a time."""
        async with self._lock:
            if self._credentials is None:
                self._credentials = self._build_credentials()
            if not self._credentials.valid:
                await asyncio.to_thread(self._credentials.refresh, Request())
            token = self._credentials.token
        if not token:
            raise RuntimeError("Google returned no ID token for the RAG")
        return token


def impersonated_id_token_credentials(audience: str, service_account: str) -> IdTokenCredentials:
    """Build ID token credentials that impersonate the RAG caller service account."""
    source, _project = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
    # google-auth's impersonation classes ship without type hints.
    target = impersonated_credentials.Credentials(  # type: ignore[no-untyped-call]
        source_credentials=source,
        target_principal=service_account,
        target_scopes=[CLOUD_PLATFORM_SCOPE],
    )
    credentials: IdTokenCredentials = impersonated_credentials.IDTokenCredentials(  # type: ignore[no-untyped-call]
        target, target_audience=audience, include_email=True
    )
    return credentials
