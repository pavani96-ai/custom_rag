"""Tests for search routing through the LlamaIndex chunk index. No real OpenSearch is called."""

import json
from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.utils import node_to_metadata_dict

from app.api import answer_pipeline, auth
from app.api import routes as retrieval
from app.api.main import app
from app.config.settings import get_settings
from app.exception_handling.exceptions import RerankError
from app.rag.storage import vectorstore
from app.schema.models import CitedPassage, Passage


@pytest.fixture(autouse=True)
def member_of_collection(monkeypatch):  # type: ignore[no-untyped-def]
    """Treat the caller as an owner, so handlers called directly skip the database check."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "owner")
    )


def wrapper_hit(chunk_id: str, text: str, document_id: str, score: float) -> dict:
    """Build one hit in the shape the LlamaIndex OpenSearch wrapper parses."""
    node = TextNode(
        id_=chunk_id,
        text=text,
        metadata={
            "chunk_id": chunk_id, "source_document_id": document_id, "filename": "report.pdf",
            "page": 2,
        },
    )
    return {
        "_id": chunk_id, "_score": score,
        "_source": {"text": text, "metadata": node_to_metadata_dict(node, remove_text=True)},
    }


def test_search_returns_ranked_passages(monkeypatch) -> None:
    """Vector and keyword branches are fused, and each passage keeps its citation metadata."""
    collection_id, document_id = str(uuid4()), str(uuid4())
    vector_id, keyword_id = str(uuid4()), str(uuid4())
    embedder = Mock()
    embedder.dimension = 512
    embedder.embed.return_value = [[0.5, 0.5]]
    monkeypatch.setattr(answer_pipeline, "ready_document_ids", lambda conn, cid: [document_id])

    client = Mock()
    client.info.return_value = {"version": {"number": "2.18.0"}}
    seen: list[str] = []

    def search(*, index, body, **kwargs):  # type: ignore[no-untyped-def]
        assert index == get_settings().opensearch_index_name
        query = json.dumps(body["query"])
        assert "metadata.collection_id" in query and collection_id in query
        if "knn" in query:
            seen.append("vector")
            hit = wrapper_hit(vector_id, "A passage from page two.", document_id, 1.5)
        else:
            seen.append("keyword")
            hit = wrapper_hit(keyword_id, "Keyword match.", document_id, 1.5)
        return {"timed_out": False, "hits": {"hits": [hit]}}

    client.search.side_effect = search
    monkeypatch.setattr(vectorstore, "OpenSearch", lambda *args, **kwargs: client)
    monkeypatch.setattr(answer_pipeline, "rerank_sources", fake_rerank)
    assert "post" in app.openapi()["paths"]["/collections/{collection_id}/search"]

    response = retrieval.search_collection(
        UUID(collection_id), retrieval.SearchIn(query=" A question? ", top_k=3), Mock(), embedder,
        get_settings(),
    )

    assert sorted(seen) == ["keyword", "vector"]
    scores = {passage.chunk_id: passage.score for passage in response}
    settings = get_settings()
    assert scores == {
        UUID(vector_id): settings.retrieval_vector_weight / (settings.retrieval_rrf_k + 1),
        UUID(keyword_id): settings.retrieval_keyword_weight / (settings.retrieval_rrf_k + 1),
    }
    assert all(passage.filename == "report.pdf" and passage.page == 2 for passage in response)
    client.close.assert_called_once()
    embedder.embed.assert_called_with(["A question?"])


def test_empty_collection_skips_embedding(monkeypatch) -> None:
    """A collection with no ready documents returns nothing and never calls the embedder."""
    embedder = Mock()
    monkeypatch.setattr(answer_pipeline, "ready_document_ids", lambda conn, cid: [])
    response = retrieval.search_collection(
        uuid4(), retrieval.SearchIn(query="question"), Mock(), embedder, get_settings()
    )
    assert response == []
    embedder.embed.assert_not_called()


def fake_rerank(passages, query, top_n, settings):  # type: ignore[no-untyped-def]
    """Stand in for Jina reranking: keep the given order and cite each passage."""
    return [
        CitedPassage(source_id=i + 1, passage=p, rerank_score=p.score)
        for i, p in enumerate(passages[:top_n])
    ]


def test_search_reranks_forty_candidates_to_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search fetches 40 candidates, then keeps the top_k that the reranker orders first."""
    fetched: list[int] = []
    reranked: list[int] = []
    candidates = [passage_at(n) for n in range(20)]

    def fake_search(conn: Any, cid: Any, body: Any, embedder: Any, settings: Any) -> list:
        fetched.append(body.top_k)
        return candidates

    def reversing_rerank(passages: list, query: str, top_n: int, settings: Any) -> list:
        reranked.append(top_n)
        ordered = list(reversed(passages))[:top_n]
        return [
            CitedPassage(source_id=i + 1, passage=p, rerank_score=0.0)
            for i, p in enumerate(ordered)
        ]

    monkeypatch.setattr(answer_pipeline, "search_passages", fake_search)
    monkeypatch.setattr(answer_pipeline, "rerank_sources", reversing_rerank)
    result = answer_pipeline.search_reranked(
        Mock(), uuid4(), retrieval.SearchIn(query="question", top_k=3), Mock(), get_settings()
    )
    assert fetched == [40]
    assert reranked == [3]
    expected = [candidates[19], candidates[18], candidates[17]]
    assert [p.chunk_id for p in result] == [p.chunk_id for p in expected]


def test_search_with_no_passages_returns_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """No candidates means no reranking call and an empty result."""
    monkeypatch.setattr(answer_pipeline, "search_passages", lambda *args: [])
    result = answer_pipeline.search_reranked(
        Mock(), uuid4(), retrieval.SearchIn(query="question"), Mock(), get_settings()
    )
    assert result == []


def passage_at(n: int) -> Passage:
    """Build a passage whose chunk ID and score depend on n."""
    return Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="report.pdf", page=1, text=f"passage {n}",
        score=float(n),
    )


def test_chat_retrieval_request_accepts_rerank_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chat builds a fresh request with RERANK_CANDIDATES; the model must accept that count."""
    fetched: list[int] = []

    def fake_search(conn: Any, cid: Any, body: Any, embedder: Any, settings: Any) -> list:
        fetched.append(body.top_k)
        return []

    monkeypatch.setattr(answer_pipeline, "search_passages", fake_search)
    monkeypatch.setattr(answer_pipeline, "rerank_sources", lambda *args: [])
    settings = get_settings()
    answer_pipeline.retrieve_for_question(Mock(), Mock(), uuid4(), "question", settings)
    assert fetched == [settings.rerank_candidates]


def test_rerank_failure_logs_the_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 503 from reranking is logged with its stage and the provider's own error."""
    logged: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        answer_pipeline.logger, "error", lambda event, **kw: logged.append((event, kw))
    )

    def failing(*args: Any) -> list:
        raise RerankError("rerank failed") from RuntimeError("429 rate limit")

    monkeypatch.setattr(answer_pipeline, "rerank_passages", failing)
    with pytest.raises(HTTPException):
        answer_pipeline.rerank_sources([passage_at(1)], "q", 3, get_settings())
    assert logged[0][0] == "provider_failed"
    assert logged[0][1]["stage"] == "rerank"
    assert "429 rate limit" in logged[0][1]["error"]
