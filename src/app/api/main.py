"""FastAPI application entry point: logging, tracing, CORS, and the request middleware."""

import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from opentelemetry.trace import Span

from app.api.routes import router
from app.config.settings import get_settings
from app.observability import get_logger, metrics, start_log_context, tracing
from app.rag.providers import llm
from app.rag.storage.chunk_store import close_async_chunk_stores

# Methods and headers the web UI (another origin) sends to the API.
CORS_METHODS = ["GET", "POST", "PUT", "DELETE"]
CORS_HEADERS = ["content-type", "x-request-id", "authorization"]

settings = get_settings()
tracing.configure_tracing("rag-api")
# After configure_tracing: Langfuse adds its exporter to the app's tracer provider.
tracing.configure_langfuse(settings)
metrics.install_usage_logging()
tracer = tracing.get_tracer(__name__)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Install metrics at start (Prometheus locally, push in cloud); send queued traces at stop."""
    metrics.setup_metrics("rag-api")
    metrics.register_api_gauges(settings)
    try:
        llm.warm_models(settings)
    except (HTTPException, *llm.GENERATION_ERRORS) as caught:
        logger.warning("model_warmup_failed", error_type=type(caught).__name__)
    yield
    await close_async_chunk_stores()
    tracing.shutdown_langfuse()


def parse_origins(raw: str) -> list[str]:
    """Split a comma-separated origin list, dropping blanks and surrounding spaces."""
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(title="Document workspace API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=parse_origins(settings.web_origins),
    allow_methods=CORS_METHODS, allow_headers=CORS_HEADERS, expose_headers=["x-request-id"],
)
app.include_router(router)


@app.middleware("http")
async def add_request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind a request ID to every log line, trace the request, and log and count it once.

    A request that raises is still logged and counted, as a 500, before the error goes on.
    """
    request_id = resolve_request_id(request.headers.get("x-request-id"))
    start_log_context(request_id=request_id)
    started = time.perf_counter()
    status_code = 500
    with tracer.start_as_current_span(f"HTTP {request.method}") as span:
        _start_span(span, request, request_id)
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            span.set_attribute("http.response.status_code", status_code)
            _finish_request(request, status_code, started)
    response.headers["x-request-id"] = request_id
    return response


def resolve_request_id(header_value: str | None) -> str:
    """Reuse a client request ID made of letters, digits, '-' or '_', else generate one."""
    if header_value and _is_safe_request_id(header_value):
        return header_value
    return uuid.uuid4().hex


def _is_safe_request_id(value: str) -> bool:
    """Return True when the ID is short enough and contains only safe characters."""
    return (
        len(value) <= settings.request_id_max_length
        and re.fullmatch(settings.request_id_pattern, value) is not None
    )


def _start_span(span: Span, request: Request, request_id: str) -> None:
    """Put the method, path, and request ID on the request span."""
    span.set_attribute("http.request.method", request.method)
    span.set_attribute("url.path", request.url.path)
    span.set_attribute("request.id", request_id)


def _finish_request(request: Request, status_code: int, started: float) -> None:
    """Log one line for the request and record its metric, with one measured duration."""
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "request_completed", method=request.method, path=request.url.path,
        status_code=status_code, duration_ms=duration_ms,
        user_id=getattr(request.state, "user_id", None),
    )
    metrics.record_request(request.method, route_template(request), status_code, duration_ms)


def route_template(request: Request) -> str:
    """Return the matched route's path template, or 'unmatched' so raw paths never become labels."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")
