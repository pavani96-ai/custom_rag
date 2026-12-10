"""Question split: a multihop question's parts are searched and reranked on their own."""

from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from async_fakes import aresult
from llama_index.core.schema import NodeWithScore, TextNode
from route_patches import patch_routes

from app.config.settings import Settings
from app.rag.services import hybrid_pipeline
from app.schema.models import CitedPassage, Passage, SearchIn

pytestmark = pytest.mark.anyio


def passage(text: str, score: float = 1.0) -> Passage:
    """Build a passage with its own chunk ID."""
    return Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="novel.txt", page=1, text=text,
        score=score,
    )


def node(node_id: str, score: float) -> NodeWithScore:
    """Build a scored node."""
    return NodeWithScore(node=TextNode(id_=node_id, text=node_id), score=score)


def settings(**values: Any) -> Settings:
    """Settings with a project, neighbors off, and any overrides."""
    return Settings(
        google_cloud_project="test", neighbor_chunks=0, neighbor_chunks_multihop=0, **values
    )


async def test_split_failure_searches_the_question_as_it_is(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: Any) -> None:
        raise RuntimeError("504")

    monkeypatch.setattr(hybrid_pipeline, "build_llm", failing)
    assert await hybrid_pipeline.split_question(settings(), "question") == []


class Recorder:
    """Records search calls and stands in for search and both rerank paths."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.searches: list[tuple[str, int]] = []
        self.part_searches: list[list[str]] = []
        self.single: list[str] = []

    async def search(
        self, db: Any, cid: Any, body: SearchIn, embedder: Any, s: Settings
    ) -> list:
        """Record the query and candidate count."""
        self.searches.append((body.query, body.top_k))
        return [passage(body.query)]

    async def rerank_parts(self, searches: list, s: Settings, multihop: bool = False) -> list:
        """Record the questions of a split rerank."""
        self.part_searches.append([query for query, _ in searches])
        return [CitedPassage(source_id=1, passage=searches[0][1][0], rerank_score=1.0)]

    async def rerank(self, passages: list, query: str, top_n: int, s: Settings, m: bool) -> list:
        """Record a single rerank."""
        self.single.append(query)
        return [CitedPassage(source_id=1, passage=passages[0], rerank_score=1.0)]


def patched(monkeypatch: pytest.MonkeyPatch, parts: list[str]) -> tuple[Recorder, list[str]]:
    """Patch search, rerank, and the split; return the recorder and the split's questions."""
    recorder = Recorder()
    asked: list[str] = []
    patch_routes(monkeypatch, "search_passages", recorder.search)
    patch_routes(monkeypatch, "rerank_part_sources", recorder.rerank_parts)
    patch_routes(monkeypatch, "rerank_sources", recorder.rerank)
    patch_routes(monkeypatch, "split_question", aresult(
        lambda s, question: asked.append(question) or parts
    )
    )
    return recorder, asked


async def test_multihop_question_searches_the_whole_and_each_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, asked = patched(monkeypatch, ["part one?", "part two?"])
    config = settings()
    body = SearchIn(query="whole?", multihop=True)
    await hybrid_pipeline.retrieve_sources(Mock(), uuid4(), body, Mock(), config)
    assert asked == ["whole?"]
    assert recorder.searches == [
        ("whole?", config.rerank_candidates), ("part one?", config.question_part_candidates),
        ("part two?", config.question_part_candidates),
    ]
    assert recorder.part_searches == [["whole?", "part one?", "part two?"]]
    assert recorder.single == []


async def test_single_part_question_makes_no_split_call(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder, asked = patched(monkeypatch, ["unused?"])
    await hybrid_pipeline.retrieve_sources(
        Mock(), uuid4(), SearchIn(query="q?"), Mock(), settings()
    )
    assert asked == []
    assert recorder.searches == [("q?", 40)]
    assert recorder.single == ["q?"]
