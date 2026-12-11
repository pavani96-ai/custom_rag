"""Structured JSON logging shared by the API and the worker.

Each log line carries the OpenTelemetry trace and span IDs of the active span, so a log can be
matched to its trace. When a Google Cloud project is set, lines also carry the Cloud Logging
trace field and a severity field.
"""

import logging
import sys
from collections.abc import MutableMapping
from typing import Any, TextIO

import structlog
from opentelemetry import trace

from app.config.settings import get_settings

Processor = Any
_configured = False


def add_trace_context(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Add trace_id and span_id from the active OpenTelemetry span, when one is valid."""
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict["trace_id"] = format(context.trace_id, "032x")
        event_dict["span_id"] = format(context.span_id, "016x")
    return event_dict


def make_gcp_fields(project: str) -> Processor:
    """Return a processor that adds Cloud Logging severity and trace fields for a project."""

    def add_gcp_fields(
        _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
    ) -> MutableMapping[str, Any]:
        """Set severity from the log level and link the line to its trace in Cloud Logging."""
        event_dict["severity"] = str(event_dict.get("level", "info")).upper()
        trace_id = event_dict.get("trace_id")
        if trace_id and project:
            event_dict["logging.googleapis.com/trace"] = f"projects/{project}/traces/{trace_id}"
        return event_dict

    return add_gcp_fields


def configure_logging(level: str, gcp_project: str = "", stream: TextIO | None = None) -> None:
    """Send every log line to stream (stdout unless a CLI keeps stdout for its output) as JSON.

    stdout is looked up here, not in the signature, so a test that swaps sys.stdout sees the logs.
    App code does not call this: `get_logger` does, with the settings.
    """
    global _configured
    _configured = True
    logging.basicConfig(
        format="%(message)s", stream=stream or sys.stdout, level=level.upper(), force=True
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars, structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True), add_trace_context,
            make_gcp_fields(gcp_project), structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def ensure_logging_configured() -> None:
    """Set logging up from settings (LOG_LEVEL, GOOGLE_CLOUD_PROJECT, LOG_STREAM) once."""
    global _configured
    if _configured:
        return
    settings = get_settings()
    stream = sys.stderr if settings.log_stream == "stderr" else sys.stdout
    configure_logging(settings.log_level, settings.google_cloud_project, stream)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return the logger for a module: call it as `logger = get_logger(__name__)`.

    The first call sets logging up from settings, so no entry point has to.
    """
    ensure_logging_configured()
    return structlog.get_logger(name)


def start_log_context(**fields: Any) -> None:
    """Start a fresh log context (one request or job): drop old fields and bind these to every
    log line that follows."""
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(**fields)


def bind_log_context(**fields: Any) -> None:
    """Add fields to the current log context without dropping the ones already bound."""
    structlog.contextvars.bind_contextvars(**fields)


def log_context_value(name: str) -> str:
    """Return one field of the current log context as text, or '' when it is not set."""
    value = structlog.contextvars.get_contextvars().get(name)
    return "" if value is None else str(value)
