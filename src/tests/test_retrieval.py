"""Tests for search routing through the Neo4j chunk store. No real Neo4j or Vertex call is made."""

from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from async_fakes import aresult
from google.api_core.exceptions import ResourceExhausted
from llama_index.core.schema import NodeWithScore, TextNode
from route_patches import patch_routes

from app.api import auth
from app.api import routes as retrieval
from app.api.main import app
from app.config.settings import get_settings
from app.rag.services import hybrid_pipeline
from app.schema.models import CitedPassage, Passage, SearchIn

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def member_of_collection(monkeypatch):  # type: ignore[no-untyped-def]
    """Treat the caller as an owner, so handlers called directly skip the database check."""
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )


class FakeSearchStore:
    """An async chunk store with one vector hit and one keyword hit; records each search."""

    def __init__(self, vector_id: str, keyword_id: str, document_id: str) -> None:
        """Keep the chunk and document IDs the searches return."""
        self.hits = {"vector": (vector_id, "A passage from page two."),
                     "keyword": (keyword_id, "Keyword match.")}
        self.document_id = document_id
        self.calls: list[tuple[str, str, list[str]]] = []

    def _match(self, branch: str) -> NodeWithScore:
        """Build the branch's hit with the citation metadata a stored chunk has."""
        chunk_id, text = self.hits[branch]
        node = TextNode(
            id_=chunk_id, text=text,
            metadata={
                "chunk_id": chunk_id, "source_document_id": self.document_id,
                "filename": "report.pdf", "page": 2,
            },
        )
        return NodeWithScore(node=node, score=1.5)

    async def vector_search(
        self, embedding: list[float], collection_id: str, document_ids: list[str], top_k: int,
        index: str = "chunk_embedding",
    ) -> list[NodeWithScore]:
        """Record the scoped search and return the vector hit."""
        self.calls.append(("vector", collection_id, document_ids))
        return [self._match("vector")]

    async def keyword_search(
        self, query: str, collection_id: str, document_ids: list[str], top_k: int
    ) -> list[NodeWithScore]:
        """Record the scoped search and return the keyword hit."""
        self.calls.append(("keyword", collection_id, document_ids))
        return [self._match("keyword")]


async def test_search_returns_ranked_passages(monkeypatch) -> None:
    """Vector and keyword branches are fused, and each passage keeps its citation metadata."""
    collection_id, document_id = str(uuid4()), str(uuid4())
    vector_id, keyword_id = str(uuid4()), str(uuid4())
    embedder = Mock()
    embedder.aembed = AsyncMock(return_value=[[0.5, 0.5]])
    patch_routes(monkeypatch, "ready_document_ids", aresult(lambda conn, cid: [document_id]))
    store = FakeSearchStore(vector_id, keyword_id, document_id)
    monkeypatch.setattr(hybrid_pipeline, "get_async_chunk_store", lambda settings: store)
    patch_routes(monkeypatch, "rerank_sources", fake_rerank)
    assert "post" in app.openapi()["paths"]["/collections/{collection_id}/search"]
    settings = get_settings().model_copy(update={"retrieval_graph_weight": 0.0})

    response = await retrieval.search_collection(
        UUID(collection_id), SearchIn(query=" A question? ", top_k=3), Mock(), embedder,
        settings,
    )

    assert sorted(store.calls) == [
        ("keyword", collection_id, [document_id]), ("vector", collection_id, [document_id]),
    ]
    scores = {passage.chunk_id: passage.score for passage in response}
    assert scores == {
        UUID(vector_id): settings.retrieval_vector_weight / (settings.retrieval_rrf_k + 1),
        UUID(keyword_id): settings.retrieval_keyword_weight / (settings.retrieval_rrf_k + 1),
    }
    assert all(passage.filename == "report.pdf" and passage.page == 2 for passage in response)
    embedder.aembed.assert_awaited_once_with(["A question?"])


async def test_empty_collection_skips_embedding(monkeypatch) -> None:
    """A collection with no ready documents returns nothing and never calls the embedder."""
    embedder = Mock()
    patch_routes(monkeypatch, "ready_document_ids", aresult(lambda conn, cid: []))
    response = await retrieval.search_collection(
        uuid4(), SearchIn(query="question"), Mock(), embedder, get_settings()
    )
    assert response == []
    embedder.aembed.assert_not_called()


async def fake_rerank(  # type: ignore[no-untyped-def]
    passages, query, top_n, settings, multihop=False
):
    """Stand in for reranking: keep the given order and cite each passage."""
    return [
        CitedPassage(source_id=i + 1, passage=p, rerank_score=p.score)
        for i, p in enumerate(passages[:top_n])
    ]


async def test_search_reranks_forty_candidates_to_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search fetches 40 candidates, then keeps the top_k that the reranker orders first."""
    fetched: list[int] = []
    reranked: list[int] = []
    candidates = [passage_at(n) for n in range(20)]

    async def fake_search(conn: Any, cid: Any, body: Any, embedder: Any, settings: Any) -> list:
        fetched.append(body.top_k)
        return candidates

    async def reversing_rerank(
        passages: list, query: str, top_n: int, settings: Any, multihop: bool = False,
    ) -> list:
        reranked.append(top_n)
        ordered = list(reversed(passages))[:top_n]
        return [
            CitedPassage(source_id=i + 1, passage=p, rerank_score=0.0)
            for i, p in enumerate(ordered)
        ]

    patch_routes(monkeypatch, "search_passages", fake_search)
    patch_routes(monkeypatch, "rerank_sources", reversing_rerank)
    result = await hybrid_pipeline.search_reranked(
        Mock(), uuid4(), SearchIn(query="question", top_k=3), Mock(), get_settings()
    )
    assert fetched == [40]
    assert reranked == [3]
    expected = [candidates[19], candidates[18], candidates[17]]
    assert [p.chunk_id for p in result] == [p.chunk_id for p in expected]


async def test_a_multihop_search_takes_the_checked_question_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/search with multihop uses the router's checked search and cuts it to top_k; without it the
    plain search runs."""
    sources = [CitedPassage(source_id=n, passage=passage_at(n), rerank_score=0.0) for n in range(9)]
    asked: list[bool] = []

    async def fake_retrieve(db: Any, cid: Any, body: Any, embedder: Any, settings: Any) -> list:
        asked.append(body.multihop)
        return sources

    monkeypatch.setattr(hybrid_pipeline, "retrieve_sources", fake_retrieve)
    result = await hybrid_pipeline.search_reranked(
        Mock(), uuid4(), SearchIn(query="a and b", top_k=4, multihop=True), Mock(), get_settings()
    )
    assert asked == [True]
    assert [p.chunk_id for p in result] == [s.passage.chunk_id for s in sources[:4]]


def passage_at(n: int) -> Passage:
    """Build a passage whose chunk ID and score depend on n."""
    return Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="report.pdf", page=1, text=f"passage {n}",
        score=float(n),
    )


class RateLimitedRerank:
    """Stands in for AsyncVertexRerank: fails with a 429 a set number of times."""

    calls = 0
    failures = 0

    def __init__(self, **kwargs: Any) -> None:
        """Accept the reranker's settings."""

    async def apostprocess_nodes(self, nodes: list, query_str: str) -> list:
        """Raise the rate-limit error until the failures are used up, then keep the order."""
        RateLimitedRerank.calls += 1
        if RateLimitedRerank.calls <= RateLimitedRerank.failures:
            raise ResourceExhausted("Quota exceeded")
        return nodes


async def run_rerank_with(monkeypatch: pytest.MonkeyPatch, failures: int) -> list:
    """Rerank two nodes with the rate-limited fake; no waiting between attempts."""
    from llama_index.core.schema import NodeWithScore

    from app.rag.retrieval import retrieval as search

    RateLimitedRerank.calls, RateLimitedRerank.failures = 0, failures
    monkeypatch.setattr(search, "AsyncVertexRerank", RateLimitedRerank)
    settings = get_settings().model_copy(
        update={
            "rerank_retry_attempts": 3, "rerank_retry_base_s": 0.0,
            "google_cloud_project": "test-project",
        }
    )
    nodes = [NodeWithScore(node=TextNode(id_=i, text=i), score=1.0) for i in ("a", "b")]
    return await search._run_rerank(nodes, "q", 2, settings)


async def test_rerank_waits_out_a_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-08: a 429 from the ranker is retried instead of failing the question."""
    ranked = await run_rerank_with(monkeypatch, failures=2)
    assert [n.node.node_id for n in ranked] == ["a", "b"]
    assert RateLimitedRerank.calls == 3


@pytest.mark.asyncio
async def test_search_over_an_old_layout_collection_says_to_reingest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chunk with no chunk ID gives a 409 that tells the user to re-ingest, not a 500."""
    from fastapi import HTTPException

    from app.rag.prompts import prompts

    old = NodeWithScore(node=TextNode(text="old", metadata={"collection_id": "c"}), score=0.5)
    monkeypatch.setattr(hybrid_pipeline.retrieval, "fused_search", AsyncMock(return_value=[old]))
    monkeypatch.setattr(hybrid_pipeline, "get_async_chunk_store", Mock())
    body = SearchIn(query="q")
    with pytest.raises(HTTPException) as caught:
        await hybrid_pipeline._run_search("c", ["d"], body, Mock(), get_settings())
    assert caught.value.status_code == 409
    assert caught.value.detail == prompts.STALE_INDEX
