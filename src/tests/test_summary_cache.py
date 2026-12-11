"""Tests for cached generic summaries (generic + focus). No provider or database calls."""

from typing import Any

import pytest
from async_fakes import aresult

from app.rag.prompts.prompts import GENERIC_SUMMARY_QUESTION
from app.rag.services import summary_pipeline

pytestmark = pytest.mark.anyio

TEXTS = ["First chunk.", "Second chunk."]


class FakeStore:
    """An in-memory document_summaries table."""

    def __init__(self) -> None:
        """Start empty."""
        self.rows: dict[tuple[str, str], str] = {}

    async def read(self, conn: Any, document_id: str, identity: str) -> str | None:
        """Return the stored text for the key, if any."""
        return self.rows.get((document_id, identity))

    async def write(
        self, conn: Any, document_id: str, identity: str, model: str, text: str
    ) -> None:
        """Store the text under the key."""
        self.rows[(document_id, identity)] = text


def use_store(monkeypatch: Any) -> FakeStore:
    """Replace the summary queries with an in-memory store."""
    store = FakeStore()
    monkeypatch.setattr(summary_pipeline, "cached_summary", store.read)
    monkeypatch.setattr(summary_pipeline, "store_summary", store.write)
    return store


def counting_summarizer(calls: list[str]) -> Any:
    """Return a summarize function that records each question it is asked."""

    async def summarize(question: str) -> str:
        calls.append(question)
        return f"summary {len(calls)}"

    return summarize


async def test_miss_writes_the_summary_and_a_hit_makes_no_model_call(monkeypatch: Any) -> None:
    """The first generic question summarizes and stores; the second reads the store only."""
    store = use_store(monkeypatch)
    calls: list[str] = []
    first = await summary_pipeline.generic_summary(
        None, "doc-1", TEXTS, "flash", counting_summarizer(calls)
    )
    again = await summary_pipeline.generic_summary(
        None, "doc-1", TEXTS, "flash", counting_summarizer(calls)
    )
    assert first == again == "summary 1"
    assert calls == [GENERIC_SUMMARY_QUESTION]
    assert len(store.rows) == 1


async def test_changed_chunks_or_model_rebuild_the_summary(monkeypatch: Any) -> None:
    """A reingest (new chunk text) or another model gives a new identity, so a new summary."""
    use_store(monkeypatch)
    calls: list[str] = []
    summarize = counting_summarizer(calls)
    await summary_pipeline.generic_summary(None, "doc-1", TEXTS, "flash", summarize)
    await summary_pipeline.generic_summary(
        None, "doc-1", [*TEXTS, "Third chunk."], "flash", summarize
    )
    await summary_pipeline.generic_summary(None, "doc-1", TEXTS, "flash-lite", summarize)
    assert len(calls) == 3


async def test_a_failed_store_still_returns_the_summary(monkeypatch: Any) -> None:
    """The answer is not lost when writing the cache fails."""
    monkeypatch.setattr(summary_pipeline, "cached_summary", aresult(lambda *args: None))

    async def broken(*args: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(summary_pipeline, "store_summary", broken)
    text = await summary_pipeline.generic_summary(
        None, "doc-1", TEXTS, "flash", aresult(lambda q: "fresh")
    )
    assert text == "fresh"
