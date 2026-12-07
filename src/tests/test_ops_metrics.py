"""Tests for operational, cost, and data metrics. Provider and database calls are stubbed."""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import psycopg
import pytest
import redis
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from pydantic import SecretStr

from app.config.settings import Settings
from app.observability import gauges
from app.observability import metrics as metrics_module
from app.observability.llm_usage import record_call
from app.observability.metrics import RagMetrics
from app.rag.providers import embedder as embedder_module
from app.rag.providers.embedder import JinaEmbedder
from app.rag.providers.llm import token_usage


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


def test_timeouts_and_other_failures_are_classified(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A timeout is counted as a timeout; anything else as an error. The message is not a label."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_provider_error("gemini", httpx.ReadTimeout("slow model"))
    metrics_module.record_provider_error("gemini", ValueError("bad request"))

    totals = sum_by_attributes(reader, "rag_provider_errors")
    assert totals == {
        (("kind", "timeout"), ("provider", "gemini")): 1,
        (("kind", "error"), ("provider", "gemini")): 1,
    }


def test_query_routes_are_counted(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Each route the router picks is counted, so the query mix is visible."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_query_route("documents")
    metrics_module.record_query_route("documents")
    metrics_module.record_query_route("table")

    totals = sum_by_attributes(reader, "rag_query_route")
    assert totals == {(("route", "documents"),): 2, (("route", "table"),): 1}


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


def test_zero_price_counts_tokens_but_no_cost(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """With a zero cost, tokens are still counted and no cost is recorded."""
    reader = in_memory_metrics(monkeypatch)

    metrics_module.record_llm_usage("gemini-test", "answer", 10, 5, 0.0)

    assert sum_by_attributes(reader, "rag_llm_tokens")
    assert sum_by_attributes(reader, "rag_llm_cost") == {}


def test_token_usage_reads_gemini_counts_only_when_present() -> None:
    """Counts come from usage_metadata; missing or non-numeric counts give None, not a guess."""
    with_counts = SimpleNamespace(
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=7)
    )

    assert token_usage(with_counts) == (12, 7)
    assert token_usage(SimpleNamespace()) is None
    assert token_usage(Mock()) is None


def test_response_without_usage_records_nothing(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A response that reports no usage adds no token counts."""
    reader = in_memory_metrics(monkeypatch)

    record_call("answer", "gemini-test", None, None)

    assert sum_by_attributes(reader, "rag_llm_tokens") == {}


def test_rate_limit_retry_is_counted(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """One rate-limited call that succeeds on retry counts one limit and one retry for Jina."""
    reader = in_memory_metrics(monkeypatch)
    monkeypatch.setattr(embedder_module.time, "sleep", lambda _seconds: None)
    model = Mock()
    model.get_text_embedding_batch.side_effect = [
        RuntimeError("Rate limit exceeded"),
        [[0.1, 0.2]],
    ]
    embedder = JinaEmbedder(Settings(jina_api_key=SecretStr("test-key")), "retrieval.passage")
    embedder._model = model

    assert embedder.embed(["text"]) == [[0.1, 0.2]]

    assert sum_by_attributes(reader, "rag_provider_rate_limited") == {(("provider", "jina"),): 1}
    assert sum_by_attributes(reader, "rag_provider_retries") == {(("provider", "jina"),): 1}


def test_document_observations_include_every_status() -> None:
    """A status with no documents still reports zero, so its series exists on the dashboard."""
    observations = gauges.document_observations({"ready": 3})

    values = {item.attributes["status"]: item.value for item in observations}
    assert values == {"queued": 0, "processing": 0, "ready": 3, "failed": 0}


def test_failed_reads_produce_no_samples(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """When Redis or PostgreSQL cannot answer, the gauge has no sample instead of a fake zero."""

    def broken_redis(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise redis.ConnectionError("down")

    def broken_postgres(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(gauges.redis.Redis, "from_url", broken_redis)
    monkeypatch.setattr(gauges.psycopg, "connect", broken_postgres)

    assert gauges.read_queue_depth("redis://example") is None
    assert gauges.read_document_counts("postgresql://example") is None
    assert gauges.read_freshness_seconds("postgresql://example") is None
    assert gauges.document_observations(None) == []


def test_token_usage_reads_llama_index_raw_dicts() -> None:
    """LlamaIndex keeps .raw as a dict; its usage is read, with thinking tokens as output."""
    raw = {
        "usage_metadata": {
            "prompt_token_count": 100, "candidates_token_count": 10, "thoughts_token_count": 30,
        }
    }
    assert token_usage(raw) == (100, 40)
    assert token_usage({"usage_metadata": None}) is None
