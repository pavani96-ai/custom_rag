"""Tests for the steps that now run at the same time: search branches and summary tree levels.

The branches are fakes that wait on a shared barrier. If the code ran them one after another,
the first branch would wait alone and the barrier would time out. No provider calls are made.
"""

import threading
from typing import Any

import pytest
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import get_settings
from app.rag.retrieval import retrieval
from app.rag.routing import summary


def node(node_id: str, score: float) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


def test_search_branches_run_at_the_same_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both branches must be running together to pass the barrier, and results still fuse."""
    barrier = threading.Barrier(2, timeout=5)

    def vector(*args: Any) -> list[NodeWithScore]:
        """Wait for the keyword branch, then return the vector hits."""
        barrier.wait()
        return [node("a", 0.9), node("b", 0.1)]

    def keyword(*args: Any) -> list[NodeWithScore]:
        """Wait for the vector branch, then return the keyword hits."""
        barrier.wait()
        return [node("b", 5.0)]

    monkeypatch.setattr(retrieval, "_vector_branch", vector)
    monkeypatch.setattr(retrieval, "_keyword_branch", keyword)
    matches = retrieval.fused_search(
        index=None,  # type: ignore[arg-type]
        client=None,  # type: ignore[arg-type]
        collection_id="c",
        document_ids=["d"],
        top_k=2,
        query="q",
        settings=get_settings(),
    )
    assert {match.node.node_id for match in matches} == {"a", "b"}


def test_search_branch_error_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing branch fails the search, as it did when the branches ran in order."""

    def broken(*args: Any) -> list[NodeWithScore]:
        """Fail like an unreachable search service."""
        raise ConnectionError("search down")

    monkeypatch.setattr(retrieval, "_vector_branch", lambda *args: [node("a", 1.0)])
    monkeypatch.setattr(retrieval, "_keyword_branch", broken)
    with pytest.raises(ConnectionError):
        retrieval.fused_search(
            index=None,  # type: ignore[arg-type]
            client=None,  # type: ignore[arg-type]
            collection_id="c",
            document_ids=["d"],
            top_k=2,
            query="q",
            settings=get_settings(),
        )


def test_summary_tree_runs_levels_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tree_summarize engine is built with use_async, so each level's calls run at once."""
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: MockLLM())
    engine = summary.build_summary_engine(get_settings(), ["one", "two"])
    assert engine._response_synthesizer._use_async is True  # type: ignore[attr-defined]


def test_async_summary_still_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """With use_async on, the summary still returns text from a worker thread."""
    monkeypatch.setattr(summary, "build_llm", lambda settings, **kwargs: MockLLM(max_tokens=10))
    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(
            summary.answer_summary(get_settings(), "Summarize", ["a", "b", "c"])
        )
    )
    worker.start()
    worker.join(timeout=30)
    assert result and result[0]
