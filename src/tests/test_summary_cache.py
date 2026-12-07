"""Tests for cached generic summaries (generic + focus). No provider or database calls."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.api import question_router
from app.config.settings import get_settings
from app.rag.prompts.prompts import GENERIC_SUMMARY_QUESTION, OFF_TOPIC_REPLY
from app.rag.routing import summary_cache

TEXTS = ["First chunk.", "Second chunk."]


class FakeStore:
    """An in-memory document_summaries table."""

    def __init__(self) -> None:
        """Start empty."""
        self.rows: dict[tuple[str, str], str] = {}

    def read(self, conn: Any, document_id: str, identity: str) -> str | None:
        """Return the stored text for the key, if any."""
        return self.rows.get((document_id, identity))

    def write(self, conn: Any, document_id: str, identity: str, model: str, text: str) -> None:
        """Store the text under the key."""
        self.rows[(document_id, identity)] = text


def use_store(monkeypatch: Any) -> FakeStore:
    """Replace the summary queries with an in-memory store."""
    store = FakeStore()
    monkeypatch.setattr(summary_cache, "cached_summary", store.read)
    monkeypatch.setattr(summary_cache, "store_summary", store.write)
    return store


def counting_summarizer(calls: list[str]) -> Any:
    """Return a summarize function that records each question it is asked."""

    def summarize(question: str) -> str:
        calls.append(question)
        return f"summary {len(calls)}"

    return summarize


def test_miss_writes_the_summary_and_a_hit_makes_no_model_call(monkeypatch: Any) -> None:
    """The first generic question summarizes and stores; the second reads the store only."""
    store = use_store(monkeypatch)
    calls: list[str] = []
    first = summary_cache.generic_summary(None, "doc-1", TEXTS, "flash", counting_summarizer(calls))
    again = summary_cache.generic_summary(None, "doc-1", TEXTS, "flash", counting_summarizer(calls))
    assert first == again == "summary 1"
    assert calls == [GENERIC_SUMMARY_QUESTION]
    assert len(store.rows) == 1


def test_changed_chunks_or_model_rebuild_the_summary(monkeypatch: Any) -> None:
    """A reingest (new chunk text) or another model gives a new identity, so a new summary."""
    use_store(monkeypatch)
    calls: list[str] = []
    summarize = counting_summarizer(calls)
    summary_cache.generic_summary(None, "doc-1", TEXTS, "flash", summarize)
    summary_cache.generic_summary(None, "doc-1", [*TEXTS, "Third chunk."], "flash", summarize)
    summary_cache.generic_summary(None, "doc-1", TEXTS, "flash-lite", summarize)
    assert len(calls) == 3


def test_identity_depends_on_chunk_order() -> None:
    """The same chunks in another order are another document text."""
    forward = summary_cache.summary_identity(["a", "b"], "flash")
    backward = summary_cache.summary_identity(["b", "a"], "flash")
    assert forward != backward


def test_a_failed_store_still_returns_the_summary(monkeypatch: Any) -> None:
    """The answer is not lost when writing the cache fails."""
    monkeypatch.setattr(summary_cache, "cached_summary", lambda *args: None)

    def broken(*args: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(summary_cache, "store_summary", broken)
    text = summary_cache.generic_summary(None, "doc-1", TEXTS, "flash", lambda q: "fresh")
    assert text == "fresh"


@pytest.mark.parametrize(("reply", "focus"), [
    ('{"about_document": true, "generic": true}', "generic"),
    ('{"about_document": true, "generic": false}', "focused"),
    ('{"about_document": false, "generic": true}', "off_topic"),
])
def test_focus_call_reads_both_flags(monkeypatch: Any, reply: str, focus: str) -> None:
    """The small model's JSON reply decides off-topic, generic, or focused."""
    monkeypatch.setattr(summary_cache, "build_llm", lambda settings, model=None: "llm")
    monkeypatch.setattr(summary_cache, "json_chat", lambda llm, prompt, schema: reply)
    assert summary_cache.summary_focus(get_settings(), "Summarize it", "rag.pdf") == focus


def test_off_topic_summary_question_makes_no_summary_call(monkeypatch: Any) -> None:
    """Another book's plot sent to the summary route gets the fixed reply; no chunks are read."""
    monkeypatch.setattr(question_router, "summary_focus", lambda settings, q, name: "off_topic")
    monkeypatch.setattr(question_router, "load_document_texts", _never)
    monkeypatch.setattr(question_router, "answer_summary", _never)
    document = SimpleNamespace(document_id="doc-1", filename="red_house.txt")
    decision = SimpleNamespace(document_number=1)
    question = "What is the plot of The Hound of the Baskervilles?"
    answer = question_router._answer_summary(
        None, get_settings(), None, decision, [document], question  # type: ignore[arg-type]
    )
    assert answer is not None and answer.answer == OFF_TOPIC_REPLY
    deltas = question_router._stream_summary(
        None, get_settings(), None, decision, [document], question  # type: ignore[arg-type]
    )
    assert list(deltas or []) == [OFF_TOPIC_REPLY]


def _never(*args: Any) -> None:
    """A call an off-topic question must not make."""
    raise AssertionError("called")


def test_failed_focus_call_counts_as_focused(monkeypatch: Any) -> None:
    """A failed decision means tree_summarize on the question: always correct, only costlier."""

    def broken(*args: Any) -> str:
        raise RuntimeError("timeout")

    monkeypatch.setattr(summary_cache, "build_llm", lambda settings, model=None: "llm")
    monkeypatch.setattr(summary_cache, "json_chat", broken)
    assert summary_cache.summary_focus(get_settings(), "Summarize it", "rag.pdf") == "focused"


def test_focused_question_bypasses_the_cache(monkeypatch: Any) -> None:
    """A question about one part runs tree_summarize on the question and stores nothing."""
    store = use_store(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(
        question_router, "answer_summary",
        lambda settings, question, texts: asked.append(question) or "focused",
    )
    text = question_router._summary_text(
        None, get_settings(), "doc-1", "How does it end?", TEXTS, "focused")
    assert text == "focused"
    assert asked == ["How does it end?"]
    assert store.rows == {}


def test_generic_question_uses_the_cache(monkeypatch: Any) -> None:
    """A generic question is answered from the stored summary on the second ask."""
    use_store(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(
        question_router, "answer_summary",
        lambda settings, question, texts: asked.append(question) or "generic",
    )
    settings = get_settings()
    for _ in range(2):
        question_router._summary_text(
            None, settings, "doc-1", "Summarize the paper", TEXTS, "generic")
    assert asked == [GENERIC_SUMMARY_QUESTION]


def test_chat_sends_a_cached_summary_in_one_piece(monkeypatch: Any) -> None:
    """In chat, a generic question streams the heading and the stored text."""
    use_store(monkeypatch)
    monkeypatch.setattr(question_router, "summary_focus", lambda settings, q, name: "generic")
    monkeypatch.setattr(question_router, "load_document_texts", lambda settings, doc: TEXTS)
    monkeypatch.setattr(question_router, "answer_summary", lambda settings, q, texts: "Overview.")
    document = SimpleNamespace(document_id="doc-1", filename="rag.pdf")
    decision = SimpleNamespace(document_number=1)
    deltas = question_router._stream_summary(
        None, get_settings(), None, decision, [document], "Summarize rag.pdf"  # type: ignore[arg-type]
    )
    assert list(deltas or []) == ["## rag.pdf\n\n", "Overview."]
