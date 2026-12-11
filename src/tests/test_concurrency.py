"""Tests for the search branches, which run at the same time on one event loop.

The branches are fakes that wait on a shared barrier. If the code ran them one after another,
the first branch would wait alone and the barrier would time out. No provider calls are made.
"""

import asyncio
from typing import Any

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.config.settings import get_settings
from app.rag.retrieval import retrieval

pytestmark = pytest.mark.anyio


def node(node_id: str, score: float) -> NodeWithScore:
    """Return a scored node with the given ID."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


def search_settings() -> Any:
    """Settings with the graph branch off, so only the vector and keyword branches run."""
    return get_settings().model_copy(update={"retrieval_graph_weight": 0.0})


async def fused(settings: Any) -> list[NodeWithScore]:
    """Run fused_search with a given query embedding, so no embedder or store is needed."""
    return await retrieval.fused_search(
        None, None, "c", ["d"], 2, "q", settings, query_embedding=[0.0],  # type: ignore[arg-type]
    )


async def test_search_branches_run_at_the_same_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both branches must be running together to pass the barrier, and results still fuse."""
    barrier = asyncio.Barrier(2)

    async def vector(*args: Any) -> list[NodeWithScore]:
        """Wait for the keyword branch, then return the vector hits."""
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return [node("a", 0.9), node("b", 0.1)]

    async def keyword(*args: Any) -> list[NodeWithScore]:
        """Wait for the vector branch, then return the keyword hits."""
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return [node("b", 5.0)]

    monkeypatch.setattr(retrieval, "_vector_branch", vector)
    monkeypatch.setattr(retrieval, "_keyword_branch", keyword)
    matches = await fused(search_settings())
    assert {match.node.node_id for match in matches} == {"a", "b"}


async def test_search_branch_error_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing branch fails the search, after the other branch has finished."""
    finished: list[str] = []

    async def vector(*args: Any) -> list[NodeWithScore]:
        """Take a moment, then return a hit."""
        await asyncio.sleep(0.01)
        finished.append("vector")
        return [node("a", 1.0)]

    async def keyword(*args: Any) -> list[NodeWithScore]:
        """Fail like an unreachable search service."""
        raise ConnectionError("search down")

    monkeypatch.setattr(retrieval, "_vector_branch", vector)
    monkeypatch.setattr(retrieval, "_keyword_branch", keyword)
    with pytest.raises(ConnectionError):
        await fused(search_settings())
    assert finished == ["vector"]
