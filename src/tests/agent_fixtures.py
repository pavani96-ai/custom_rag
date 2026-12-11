"""Fixtures and helpers for the agent tests: settings, a span collector, and RAG payloads.

Registered for every test through pytest_plugins in conftest.py.
"""

from collections.abc import Callable, Iterator

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config.settings import Settings

COLLECTION_ID = "00000000-0000-4000-8000-0000000000c1"

Handler = Callable[[httpx.Request], httpx.Response]

_EXPORTER = InMemorySpanExporter()
_state = {"attached": False}


def _attach_exporter() -> None:
    """Collect spans in _EXPORTER, on the global SDK provider (installed here if missing)."""
    if _state["attached"]:
        return
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    _state["attached"] = True


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only."""
    return "asyncio"


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    """Give the test an empty span exporter that collects every finished span."""
    _attach_exporter()
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


@pytest.fixture
def agent_settings() -> Settings:
    """Local-mode agent settings with fast retries, independent of the environment."""
    return Settings(
        app_mode="local", rag_base_url="http://rag.test", rag_max_attempts=3,
        rag_backoff_initial_seconds=0.5, rag_backoff_max_seconds=8.0, rag_search_top_k=5,
        agent_worker_backoff_initial_seconds=0.001, agent_worker_backoff_max_seconds=0.01,
        agent_lookup_route=False,
    )


def passage_json(n: int, text: str = "Passage text.") -> dict[str, object]:
    """Return one passage as the API sends it."""
    return {
        "chunk_id": f"00000000-0000-4000-8000-{n:012d}",
        "document_id": "00000000-0000-4000-8000-00000000d0c1",
        "filename": "crag_corrective_rag_2024.pdf",
        "page": n,
        "text": text,
        "score": 1.0 / n,
    }
