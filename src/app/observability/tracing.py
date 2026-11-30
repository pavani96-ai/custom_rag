"""OpenTelemetry tracing setup for the API and the worker.

Spans are created in-process so log lines carry trace IDs. No exporter is attached here, so
nothing leaves the process until an exporter is added in a later change.
"""

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Tracer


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
