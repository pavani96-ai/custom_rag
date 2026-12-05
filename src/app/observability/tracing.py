"""OpenTelemetry tracing setup for the API and the worker.

Spans are created in-process so log lines carry trace IDs. No exporter is attached here. When
Langfuse tracing is on (`langfuse_tracing.py`), stages become typed Langfuse observations, which
are still spans on this provider.
"""

import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Tracer

from app.observability.langfuse_tracing import stage_observation, tracing_on
from app.observability.logs import get_logger
from app.observability.metrics import record_stage

logger = get_logger(__name__)


def configure_tracing(service_name: str) -> None:
    """Install a global tracer provider tagged with the service name. Safe to call twice."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    trace.set_tracer_provider(provider)


def get_tracer(name: str) -> Tracer:
    """Return a tracer for the named component."""
    return trace.get_tracer(name)


@contextmanager
def timed_stage(stage: str) -> Iterator[None]:
    """Run one pipeline stage inside a span and log its duration, even when it fails.

    Logs carry the stage name and milliseconds only, never question or document text.
    """
    started = time.perf_counter()
    with _stage_span(stage):
        try:
            yield
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info("stage_timing", stage=stage, duration_ms=duration_ms)
            record_stage(stage, duration_ms)


def _stage_span(stage: str) -> AbstractContextManager[Any]:
    """A Langfuse observation for the stage when tracing is on, else a plain span."""
    if tracing_on():
        return stage_observation(stage)
    return get_tracer(__name__).start_as_current_span(stage)
