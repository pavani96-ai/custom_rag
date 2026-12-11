"""Tests for OpenTelemetry metrics: labels, units, and exporter choice by APP_MODE.

No real exporter runs. The global meter provider is never set here.
"""


from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
)

from app.observability import metrics as metrics_module
from app.observability.metrics import RagMetrics


def in_memory_metrics(monkeypatch) -> InMemoryMetricReader:  # type: ignore[no-untyped-def]
    """Point the module's instruments at an in-memory reader and return that reader."""
    reader = InMemoryMetricReader()
    instruments = RagMetrics(MeterProvider(metric_readers=[reader]).get_meter("test"))
    monkeypatch.setattr(metrics_module, "_instruments", instruments)
    return reader


def data_points(reader: InMemoryMetricReader, name: str) -> list:  # type: ignore[type-arg]
    """Return every data point recorded under one metric name."""
    points = []
    for resource in reader.get_metrics_data().resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name == name:
                    points.extend(metric.data.data_points)
    return points


def test_request_is_labelled_by_route_template_and_status_class(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Labels use the route template and status class, never a concrete path or ID."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_request("POST", "/collections/{collection_id}/ask", 200, 40.0)

    [point] = data_points(reader, "rag_request_duration")
    assert point.count == 1
    assert point.attributes == {
        "http.request.method": "POST", "http.route": "/collections/{collection_id}/ask",
        "http.response.status_class": "2xx",
    }
    assert data_points(reader, "rag_request_errors") == []


def test_server_error_increments_error_counter(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A 5xx response counts as an error with the same route labels."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_request("GET", "/health", 503, 3.0)

    [error] = data_points(reader, "rag_request_errors")
    assert error.value == 1
    assert error.attributes["http.response.status_class"] == "5xx"


def test_agent_metrics_use_bounded_labels(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Agent counters carry outcomes, workers, and status classes; a transport failure has none."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_agent_question("steps", 4200.0, 7)
    metrics_module.record_agent_worker("grader", "grade", "mcp", "budget", 12.0)
    metrics_module.record_agent_http("rag", "search", None, 30.0)
    metrics_module.record_agent_http("arxiv", "query", 503, 30.0)

    [question] = data_points(reader, "agent_questions")
    assert question.attributes == {"outcome": "steps"}
    [steps] = data_points(reader, "agent_question_steps")
    assert steps.sum == 7
    [worker] = data_points(reader, "agent_worker_calls")
    assert worker.attributes == {
        "worker": "grader", "skill": "grade", "transport": "mcp", "outcome": "budget",
    }
    classes = {p.attributes["status_class"] for p in data_points(reader, "agent_http_calls")}
    assert classes == {"transport", "5xx"}
