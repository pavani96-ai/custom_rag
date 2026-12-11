"""Tests for operational, cost, and data metrics. Provider and database calls are stubbed."""


import psycopg
import pytest
import redis
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from app.observability import metrics as metrics_module
from app.observability.metrics import RagMetrics


def in_memory_metrics(monkeypatch) -> InMemoryMetricReader:  # type: ignore[no-untyped-def]
    """Point the module's instruments at an in-memory reader and return that reader."""
    reader = InMemoryMetricReader()
    instruments = RagMetrics(MeterProvider(metric_readers=[reader]).get_meter("test"))
    monkeypatch.setattr(metrics_module, "_instruments", instruments)
    return reader


def sum_by_attributes(reader: InMemoryMetricReader, name: str) -> dict:
    """Return the counter value for each distinct attribute set under one name."""
    totals: dict = {}
    data = reader.get_metrics_data()
    if data is None:
        return totals
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name != name:
                    continue
                for point in metric.data.data_points:
                    key = tuple(sorted(point.attributes.items()))
                    totals[key] = totals.get(key, 0) + point.value
    return totals


def test_usage_is_counted_by_direction_and_priced(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Tokens are counted per model, stage, and direction; the call's cost is added."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_llm_usage("gemini-test", "answer", 1_000_000, 500_000, 4.0)

    tokens = sum_by_attributes(reader, "rag_llm_tokens")
    assert tokens == {
        (("direction", "input"), ("model", "gemini-test"), ("stage", "answer")): 1_000_000,
        (("direction", "output"), ("model", "gemini-test"), ("stage", "answer")): 500_000,
    }
    cost = sum_by_attributes(reader, "rag_llm_cost")
    assert cost == {(("model", "gemini-test"), ("stage", "answer")): pytest.approx(4.0)}


def test_failed_reads_produce_no_samples(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """When Redis or PostgreSQL cannot answer, the gauge has no sample instead of a fake zero."""

    def broken_redis(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise redis.ConnectionError("down")

    def broken_postgres(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(metrics_module.redis.Redis, "from_url", broken_redis)
    monkeypatch.setattr(metrics_module.psycopg, "connect", broken_postgres)

    assert metrics_module.read_queue_depth("redis://example") is None
    assert metrics_module.read_document_counts("postgresql://example") is None
    assert metrics_module.read_freshness_seconds("postgresql://example") is None
    assert metrics_module.document_observations(None) == []
