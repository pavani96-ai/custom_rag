"""Bearer tokens for the RAG. Locally there is none; in cloud mode it is a Google ID token.

Cloud flow (docs/architecture.md, "QueryMesh agents" > "Service auth"): on GKE the agent pod's
Kubernetes service account is bound to a Google service account (Workload Identity), so
google.auth.default() returns its credentials. Those impersonate the RAG caller service account
(RAG_SERVICE_ACCOUNT), which mints an ID token whose audience is the RAG's Google OAuth client
ID (RAG_ID_TOKEN_AUDIENCE, the audience the RAG verifies).
"""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Protocol

import google.auth
from google.auth import impersonated_credentials
from google.auth.transport.requests import Request

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
BEARER_PREFIX = "Bearer "

# The signed-in user's ID token for the request being served (set by the gateway). It lives in
# a context variable, not in the graph state, so it never reaches a trace or a checkpoint.
_user_token: ContextVar[str | None] = ContextVar("rag_user_token", default=None)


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


def bearer_token(authorization: str | None) -> str | None:
    """Return the token of an 'Authorization: Bearer <token>' header, or None when absent."""
    if not authorization or not authorization.startswith(BEARER_PREFIX):
        return None
    return authorization[len(BEARER_PREFIX) :].strip() or None


@contextmanager
def user_token_scope(token: str | None) -> Iterator[None]:
    """Send this token to the RAG for the calls made inside the block (None: no override)."""
    marker = _user_token.set(token)
    try:
        yield
    finally:
        # A generator closed from another task cannot reset; its own context ends with it.
        with suppress(ValueError):
            _user_token.reset(marker)


def current_user_token() -> str | None:
    """Return the signed-in user's token for the request being served, or None."""
    return _user_token.get()


class UserTokenFirst:
    """Send the signed-in user's token when the request has one, else the service token.

    The RAG then verifies the user's own token and authorizes the collection for that user. The
    CLI, `make ingest`, and the daily job set no user token and keep the service identity.
    """

    def __init__(self, service: TokenProvider) -> None:
        """Keep the provider used when no user token is set."""
        self._service = service

    async def token(self) -> str | None:
        """Return the user's token for this request, else the service provider's token."""
        user = _user_token.get()
        return user if user else await self._service.token()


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
