"""Retrieval steps: scoped vector and BM25 branches on the chunk index, fusion, reranking."""

import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.postprocessor.jinaai_rerank import JinaRerank
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.exception_handling.exceptions import RerankError
from app.observability.langfuse_tracing import record_step
from app.observability.tracing import timed_stage
from app.rag.ingestion.keyword import bm25_search
from app.schema.models import CitedPassage, Passage

# Reciprocal rank fusion constant. 60 is the standard value from the original RRF paper.
RRF_K = 60  # Used only by reciprocal_rank_fusion, which is kept for comparison.


def build_search_filters(collection_id: str, document_ids: list[str]) -> MetadataFilters:
    """Scope a search to one collection and to the given ready documents."""
    return MetadataFilters(
        filters=[
            MetadataFilter(key="collection_id", value=collection_id),
            MetadataFilter(
                key="source_document_id", value=document_ids, operator=FilterOperator.IN
            ),
        ]
    )


def fused_search(
    index: VectorStoreIndex,
    client: OpenSearch,
    collection_id: str,
    document_ids: list[str],
    top_k: int,
    query: str,
    settings: Settings,
) -> list[NodeWithScore]:
    """Run the vector and BM25 branches at the same time, merge them by weight, keep the top.

    The branches are independent, so they run on two threads. Each thread gets a copy of the
    caller's context, so tracing spans and log fields stay attached. An error in either branch
    is raised here, as before.
    """
    filters = build_search_filters(collection_id, document_ids)
    with timed_stage("hybrid_search"), ThreadPoolExecutor(max_workers=2) as pool:
        record_step(input=query)
        vector = pool.submit(
            contextvars.copy_context().run, _vector_branch, index, filters, top_k, query
        )
        keyword = pool.submit(
            contextvars.copy_context().run,
            _keyword_branch,
            client,
            query,
            collection_id,
            document_ids,
            top_k,
            settings,
        )
        vector_matches, keyword_matches = vector.result(), keyword.result()
        weights = [settings.retrieval_vector_weight, settings.retrieval_keyword_weight]
        fused = weighted_fusion([vector_matches, keyword_matches], weights, top_k)
        record_step(output=_hits_view(fused))
    return fused


def _vector_branch(
    index: VectorStoreIndex, filters: MetadataFilters, top_k: int, query: str
) -> list[NodeWithScore]:
    """Embed the query and run the scoped k-NN search."""
    with timed_stage("vector_search"):
        record_step(input=query)
        retriever = index.as_retriever(similarity_top_k=top_k, filters=filters)
        matches = retriever.retrieve(query)
        record_step(output=_hits_view(matches))
        return matches


def _keyword_branch(
    client: OpenSearch,
    query: str,
    collection_id: str,
    document_ids: list[str],
    top_k: int,
    settings: Settings,
) -> list[NodeWithScore]:
    """Run the scoped BM25 search."""
    with timed_stage("keyword_search"):
        record_step(input=query)
        matches = bm25_search(client, query, collection_id, document_ids, top_k, settings)
        record_step(output=_hits_view(matches))
        return matches


def weighted_fusion(
    branches: list[list[NodeWithScore]], weights: list[float], top_k: int
) -> list[NodeWithScore]:
    """Merge branches with weights after rescaling each branch's scores to 0..1.

    Each branch is min-max rescaled, as LlamaIndex's relative_score mode does. A branch whose
    scores are all equal counts as 1.0 for every node. A node missing from a branch gets 0
    from that branch. The weights are the only tuning knobs.
    """
    fused_scores: dict[str, float] = {}
    first_copy: dict[str, NodeWithScore] = {}
    for branch, weight in zip(branches, weights, strict=True):
        scaled_scores = _rescale([match.get_score() for match in branch])
        for match, scaled in zip(branch, scaled_scores, strict=True):
            node_id = match.node.node_id
            fused_scores[node_id] = fused_scores.get(node_id, 0.0) + weight * scaled
            first_copy.setdefault(node_id, match)
    ordered_ids = sorted(fused_scores, key=lambda node_id: fused_scores[node_id], reverse=True)
    return [
        NodeWithScore(node=first_copy[node_id].node, score=fused_scores[node_id])
        for node_id in ordered_ids[:top_k]
    ]


def _rescale(scores: list[float]) -> list[float]:
    """Min-max rescale scores to 0..1. Equal scores all become 1.0."""
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high == low:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def reciprocal_rank_fusion(branches: list[list[NodeWithScore]], top_k: int) -> list[NodeWithScore]:
    """Score each node by the sum of 1 / (RRF_K + rank) across branches, then keep the top_k.

    Ranks are positions in each branch, so the branches' raw scores never need to be comparable.
    A node found by several branches keeps the first copy seen.
    """
    fused_scores: dict[str, float] = {}
    first_copy: dict[str, NodeWithScore] = {}
    for branch in branches:
        for rank, match in enumerate(branch, start=1):
            node_id = match.node.node_id
            fused_scores[node_id] = fused_scores.get(node_id, 0.0) + 1.0 / (RRF_K + rank)
            first_copy.setdefault(node_id, match)
    ordered_ids = sorted(fused_scores, key=lambda node_id: fused_scores[node_id], reverse=True)
    return [
        NodeWithScore(node=first_copy[node_id].node, score=fused_scores[node_id])
        for node_id in ordered_ids[:top_k]
    ]


def to_passage(match: NodeWithScore) -> Passage:
    """Convert a retrieved node into the public passage model."""
    meta = match.node.metadata
    return Passage(
        chunk_id=meta["chunk_id"],
        document_id=meta["source_document_id"],
        filename=meta["filename"],
        page=meta["page"],
        text=match.node.get_content(),
        score=match.get_score(),
    )


def rerank_passages(
    passages: list[Passage], query: str, top_n: int, settings: Settings
) -> list[CitedPassage]:
    """Keep the first copy of each passage, then assign citation IDs in reranked order."""
    by_id = _unique_by_chunk(passages)
    nodes = [
        NodeWithScore(node=TextNode(id_=chunk_id, text=passage.text), score=passage.score)
        for chunk_id, passage in by_id.items()
    ]
    with timed_stage("rerank"):
        record_step(input=query, metadata={"candidates": len(nodes)})
        ranked = _run_rerank(nodes, query, top_n, settings)
        record_step(output=[_ranked_view(by_id[match.node.node_id], match) for match in ranked])
    return [
        CitedPassage(
            source_id=index,
            passage=by_id[match.node.node_id],
            rerank_score=match.get_score(),
        )
        for index, match in enumerate(ranked, start=1)
    ]


def _hits_view(matches: list[NodeWithScore]) -> list[dict[str, Any]]:
    """Search hits as a trace shows them: file, page, and score (the text is on rerank)."""
    return [
        {
            "filename": match.node.metadata.get("filename"),
            "page": match.node.metadata.get("page"),
            "score": match.get_score(),
        }
        for match in matches
    ]


def _ranked_view(passage: Passage, match: NodeWithScore) -> dict[str, Any]:
    """One reranked passage as a trace shows it: file, page, score, and text."""
    return {
        "filename": passage.filename,
        "page": passage.page,
        "rerank_score": match.get_score(),
        "text": passage.text,
    }


def _run_rerank(
    nodes: list[NodeWithScore], query: str, top_n: int, settings: Settings
) -> list[NodeWithScore]:
    """Rank nodes with Jina's reranker. Raises RerankError on a missing key or failed call."""
    key = settings.jina_api_key.get_secret_value().strip()
    if not key:
        raise RerankError("Set JINA_API_KEY in .env to enable reranking.")
    reranker = JinaRerank(api_key=key, top_n=top_n, model=settings.jina_rerank_model)
    try:
        return reranker.postprocess_nodes(nodes, query_str=query)
    except (RuntimeError, KeyError, requests.RequestException) as error:
        raise RerankError("Jina reranking request failed.") from error


def _unique_by_chunk(passages: list[Passage]) -> dict[str, Passage]:
    """Map each chunk ID to its passage, dropping repeats with the same normalized text."""
    seen_text: dict[str, Passage] = {}
    for passage in passages:
        seen_text.setdefault(" ".join(passage.text.split()), passage)
    return {str(passage.chunk_id): passage for passage in seen_text.values()}
