"""Tests for OpenTelemetry metrics: labels, units, and exporter choice by APP_MODE.

No real exporter runs. The global meter provider is never set here.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    MetricExporter,
    MetricExportResult,
    PeriodicExportingMetricReader,
)

from app.api.main import route_template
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


def test_durations_are_recorded_in_seconds(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Callers pass milliseconds; the histogram stores seconds."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_first_token(850.0, "sql")

    [point] = data_points(reader, "rag_chat_first_token")
    assert point.attributes == {"route": "sql"}
    assert point.count == 1
    assert point.sum == pytest.approx(0.85)


def test_duration_histograms_use_second_buckets(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The views replace the millisecond defaults, so a 300 ms request lands in a useful bucket."""
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader], views=metrics_module.bucket_views())
    monkeypatch.setattr(metrics_module, "_instruments", RagMetrics(provider.get_meter("test")))

    metrics_module.record_request("GET", "/health", 200, 300.0)

    [point] = data_points(reader, "rag_request_duration")
    assert list(point.explicit_bounds) == list(metrics_module.REQUEST_BUCKETS)
    assert point.sum == pytest.approx(0.3)


def test_server_error_increments_error_counter(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A 5xx response counts as an error with the same route labels."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_request("GET", "/health", 503, 3.0)

    [error] = data_points(reader, "rag_request_errors")
    assert error.value == 1
    assert error.attributes["http.response.status_class"] == "5xx"


def test_stage_and_job_outcomes_are_recorded(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Stage durations and job outcomes are labelled by stage name and task outcome."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_stage("rerank", 120.5)
    metrics_module.record_job_outcome("ingestion.index_document", "completed")

    [stage] = data_points(reader, "rag_stage_duration")
    assert stage.attributes == {"stage": "rerank"}
    [job] = data_points(reader, "rag_job_outcomes")
    assert job.value == 1
    assert job.attributes == {"task": "ingestion.index_document", "outcome": "completed"}


def test_outcome_ingest_cache_and_table_counters_are_labelled(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Each new counter carries only its small fixed label set."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_answer_outcome("hybrid", "insufficient_evidence")
    metrics_module.record_ingest_path("docling")
    metrics_module.record_summary_cache(hit=True)
    metrics_module.record_table_query_failure("timeout")

    [outcome] = data_points(reader, "rag_answer_outcomes")
    assert outcome.attributes == {"route": "hybrid", "outcome": "insufficient_evidence"}
    assert data_points(reader, "rag_ingest_path")[0].attributes == {"path": "docling"}
    assert data_points(reader, "rag_summary_cache")[0].attributes == {"result": "hit"}
    assert data_points(reader, "rag_table_query_failures")[0].attributes == {"reason": "timeout"}


def test_local_mode_uses_prometheus_reader(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """APP_MODE=local selects the Prometheus reader and never the cloud exporter."""
    sentinel = object()
    monkeypatch.setattr(metrics_module, "_prometheus_reader", lambda start, port: sentinel)
    settings = Mock(is_cloud=False, google_cloud_project="")

    assert metrics_module.build_readers(settings, start_http_server=False, port=9464) == [sentinel]


def test_cloud_mode_exports_to_cloud_monitoring(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """APP_MODE=cloud pushes to Cloud Monitoring with a unique ID per process."""
    created = {}

    class FakeExporter(MetricExporter):
        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            super().__init__()
            created.update(kwargs)

        def export(self, metrics_data, **_kwargs):  # type: ignore[no-untyped-def]
            return MetricExportResult.SUCCESS

        def force_flush(self, **_kwargs) -> bool:  # type: ignore[no-untyped-def]
            return True

        def shutdown(self, **_kwargs) -> None:  # type: ignore[no-untyped-def]
            return None

    import opentelemetry.exporter.cloud_monitoring as cloud_monitoring

    monkeypatch.setattr(cloud_monitoring, "CloudMonitoringMetricsExporter", FakeExporter)
    settings = Mock(is_cloud=True, google_cloud_project="example-project")

    [reader] = metrics_module.build_readers(settings, start_http_server=False, port=9464)

    assert isinstance(reader, PeriodicExportingMetricReader)
    assert created == {"project_id": "example-project", "add_unique_identifier": True}


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (
            {"route": SimpleNamespace(path="/collections/{collection_id}/ask")},
            "/collections/{collection_id}/ask",
        ),
        ({}, "unmatched"),
    ],
)
def test_route_label_is_template_or_unmatched(scope: dict, expected: str) -> None:
    """Matched requests use the route template; unmatched paths never become labels."""
    assert route_template(SimpleNamespace(scope=scope)) == expected
