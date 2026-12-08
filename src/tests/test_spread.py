"""Tests for spread search: rerank order kept, and one shared embedding."""

from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from llama_index.core.schema import NodeWithScore
from route_patches import patch_routes

from app.api import answer_pipeline
from app.config.settings import Settings
from app.rag.ingestion.keyword import bm25_body
from app.rag.retrieval import retrieval
from app.rag.retrieval.retrieval import build_search_filters
from app.rag.services import hybrid_pipeline
from app.schema.models import Passage, SearchIn

DOC_A, DOC_B, DOC_C = (UUID(int=n) for n in (1, 2, 3))


def passage(document_id: UUID, text: str) -> Passage:
    """A short passage of the given document."""
    return Passage(
        chunk_id=uuid4(), document_id=document_id, filename="f.pdf", page=1, text=text, score=0.0,
    )


def test_chat_keeps_a_spread_question_in_rerank_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-08: chat kept 3-6 passages on broad questions. A per-document round-robin put an
    unrelated document's passage (negative rerank score) third, and the budget walk stopped
    there. Chat now keeps passages in rerank order, the same as /ask."""
    documents = [DOC_A, DOC_A, DOC_A, DOC_B, DOC_C]
    passages = [passage(doc, f"text {n}") for n, doc in enumerate(documents)]
    scores = [0.9, 0.8, 0.7, 0.6, -0.2]

    def fake_rerank(nodes: list[NodeWithScore], *args: Any) -> list[NodeWithScore]:
        return [NodeWithScore(node=n.node, score=sc) for n, sc in zip(nodes, scores, strict=True)]

    patch_routes(monkeypatch, "search_passages", lambda *args: passages)
    monkeypatch.setattr(retrieval, "_run_rerank", fake_rerank)
    settings = Settings().model_copy(update={"neighbor_chunks": 0})
    options = SearchIn(query="How do the papers differ?", spread=True)
    sources = answer_pipeline.retrieve_for_question(
        Mock(), Mock(), uuid4(), options.query, settings, options=options,
    )
    kept = [source.passage.chunk_id for source in sources]
    assert kept == [p.chunk_id for p in passages[:4]]


def test_reference_lists_are_searched_like_other_chunks() -> None:
    """No section filter in either branch (owner, 2026-12-08): only collection and documents."""
    filters = build_search_filters("col", ["d"])
    assert [f.key for f in filters.filters] == ["collection_id", "source_document_id"]
    assert "must_not" not in bm25_body("q", "col", ["d"], 5, "text")["query"]["bool"]


def test_spread_search_embeds_the_question_once_for_all_documents(
    monkeypatch: pytest.MonkeyPatch, fake_search_client: Any
) -> None:
    """One embedding call serves every document's search (count provider calls)."""
    searched: list[list[str]] = []
    embeddings: list[str] = []

    class FakeEmbedModel:
        """Counts query embeddings."""

        def __init__(self, *args: Any) -> None:
            pass

        def get_query_embedding(self, query: str) -> list[float]:
            embeddings.append(query)
            return [0.1, 0.2]

    def fake_fused(index: Any, client: Any, cid: str, docs: list[str], top_k: int,
                   query: Any, settings: Settings, **kwargs: Any) -> list:
        assert query.embedding == [0.1, 0.2] and top_k == settings.spread_candidates_per_document
        searched.append(docs)
        return []

    patch_routes(monkeypatch, "JinaLlamaEmbedding", FakeEmbedModel)
    patch_routes(monkeypatch, "search_client", fake_search_client(object()))
    patch_routes(monkeypatch, "build_vector_store", lambda *args: None)
    monkeypatch.setattr(
        hybrid_pipeline.VectorStoreIndex, "from_vector_store", lambda store, embed_model: None
    )
    patch_routes(monkeypatch, "fused_search", fake_fused)
    embedder: Any = type("E", (), {"dimension": 2})()
    body = SearchIn(query="How do the papers differ?", spread=True)
    documents = ["d1", "d2", "d3"]
    hybrid_pipeline._run_search("col", documents, body, embedder, Settings())
    assert embeddings == ["How do the papers differ?"]
    assert searched == [["d1"], ["d2"], ["d3"]]
