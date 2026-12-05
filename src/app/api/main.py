"""FastAPI application entry point."""

import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.api.routes import router
from app.config.settings import get_settings
from app.observability import configure_logging, get_logger
from app.observability.gauges import register_api_gauges
from app.observability.langfuse_tracing import configure_langfuse, shutdown_langfuse
from app.observability.llm_usage import install_usage_logging
from app.observability.metrics import record_request, setup_metrics
from app.observability.tracing import configure_tracing, get_tracer

settings = get_settings()
configure_logging(settings.log_level, settings.google_cloud_project)
configure_tracing("rag-api")
# After configure_tracing: Langfuse adds its exporter to the app's tracer provider.
configure_langfuse(settings)
install_usage_logging()
tracer = get_tracer(__name__)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Install metrics at start (Prometheus locally, push in cloud); send queued traces at stop."""
    setup_metrics("rag-api")
    register_api_gauges(settings)
    yield
    shutdown_langfuse()


def parse_origins(raw: str) -> list[str]:
    """Split a comma-separated origin list, dropping blanks and surrounding spaces."""
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(title="Document workspace API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_origins(settings.web_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["content-type", "x-request-id"],
    expose_headers=["x-request-id"],
)
app.include_router(router)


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


@app.middleware("http")
async def add_request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind a request ID to every log line and log one line per request."""
    request_id = resolve_request_id(request.headers.get("x-request-id"))
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    with tracer.start_as_current_span(f"HTTP {request.method}") as span:
        span.set_attribute("http.request.method", request.method)
        span.set_attribute("url.path", request.url.path)
        span.set_attribute("request.id", request_id)
        response: Response = await call_next(request)
        span.set_attribute("http.response.status_code", response.status_code)
        response.headers["x-request-id"] = request_id
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    record_request(request.method, route_template(request), response.status_code, duration_ms)
    return response


def route_template(request: Request) -> str:
    """Return the matched route's path template, or 'unmatched' so raw paths never become labels."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}
