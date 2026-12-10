"""`TraceMiddleware`: join the caller's trace and use the caller's token, for one request."""

from opentelemetry import context as otel_context
from opentelemetry import propagate
from starlette.types import ASGIApp, Receive, Scope, Send

from agents.retrieval.auth import bearer_token, user_token_scope


class TraceMiddleware:
    """Pure ASGI layer: join the caller's trace and use the caller's token for this request."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the app."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Extract `traceparent` and the bearer token from the headers, then run the request."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        attached = otel_context.attach(propagate.extract(headers))
        try:
            with user_token_scope(bearer_token(headers.get("authorization"))):
                await self.app(scope, receive, send)
        finally:
            otel_context.detach(attached)
