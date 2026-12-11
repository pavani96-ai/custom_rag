"""Retrieval steps: scoped vector, keyword and graph branches on Neo4j, fusion, reranking."""

import asyncio
from collections.abc import Awaitable
from itertools import zip_longest
from typing import Any

from google.api_core.exceptions import GoogleAPICallError
from google.auth.exceptions import GoogleAuthError
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from pydantic import ConfigDict

from app.config.settings import Settings
from app.exception_handling.exceptions import RerankError, StaleIndexError
from app.observability.logs import get_logger
from app.observability.metrics import record_provider_retry, record_rate_limited
from app.observability.tracing import record_step, timed_stage
from app.rag.providers import profiles
from app.rag.providers.embedder import Embedder, VertexEmbedder
from app.rag.providers.profiles import EmbeddingProfile
from app.rag.providers.reranker import VERTEX_RANK_PROVIDER, AsyncVertexRerank
from app.rag.retrieval.graph_retrieval import graph_search
from app.rag.storage.chunk_store import (
    VECTOR_INDEX,
    AsyncChunkStore,
    get_async_chunk_store,
    node_from_map,
)
from app.schema.models import CitedPassage, Passage
from app.utils.concurrency import gather_all
from app.utils.retry import awith_backoff

logger = get_logger(__name__)

RERANK_ERRORS = (GoogleAPICallError, GoogleAuthError, ValueError, KeyError, TimeoutError)
RATE_LIMITED = 429


async def fused_search(
    store: AsyncChunkStore, embedder: Embedder, collection_id: str, document_ids: list[str],
    top_k: int, query: str, settings: Settings, multihop: bool = False,
    query_embedding: list[float] | None = None, profile: EmbeddingProfile | None = None,
) -> list[NodeWithScore]:
    """Run the vector, keyword and (when its weight is above 0) graph branches at the same time.

    A collection moved to another embedding profile (owner, 2026-12-11) has its question
    embedded with that profile's model for the vector branch and searched in its index; the
    graph branch keeps the default embedding, since entity vectors stay on the default profile.

    The branches are independent asyncio tasks that share one query embedding (the caller may
    pass it). An error in the vector or keyword
    branch is raised here, once every branch has finished; a graph error is logged and that
    branch counts as empty. A multihop question uses the multihop graph weight and reads more
    graph chunks.
    """
    graph_weight = _graph_weight(settings, multihop)
    with timed_stage("hybrid_search"):
        record_step(input=query)
        embedding = asyncio.ensure_future(_query_embedding(embedder, query, query_embedding))
        vector = embedding if profile is None else _profile_embedding(profile, query, settings)
        branches = [
            _vector_branch(store, vector, collection_id, document_ids, top_k, profile),
            _keyword_branch(store, query, collection_id, document_ids, top_k),
        ]
        weights = [settings.retrieval_vector_weight, settings.retrieval_keyword_weight]
        if graph_weight > 0:
            branches.append(
                _graph_branch(store, embedding, collection_id, document_ids, multihop, settings)
            )
            weights.append(graph_weight)
        results = await gather_all(*branches)
        fused = weighted_fusion(results, weights, top_k, settings.retrieval_rrf_k)
        record_step(output=_hits_view(fused))
    return fused


def _profile_embedding(
    profile: EmbeddingProfile, query: str, settings: Settings
) -> "asyncio.Future[list[float]]":
    """Start embedding the question with the profile's model; the future holds the vector."""
    embedder = VertexEmbedder(profiles.settings_for(settings, profile), "query")
    return asyncio.ensure_future(_first(embedder.aembed([query])))


async def _first(vectors: "Awaitable[list[list[float]]]") -> list[float]:
    """Return the first vector of an embedding call."""
    return (await vectors)[0]


async def _query_embedding(
    embedder: Embedder, query: str, given: list[float] | None
) -> list[float]:
    """Return the question's embedding: the one the caller passed, else embed it once."""
    if given is not None:
        return given
    return (await embedder.aembed([query]))[0]


def _graph_weight(settings: Settings, multihop: bool) -> float:
    """Return the graph branch weight for this question; 0 means the branch is skipped."""
    if multihop:
        return settings.retrieval_graph_multihop_weight
    return settings.retrieval_graph_weight


async def _graph_branch(
    store: AsyncChunkStore, embedding: "asyncio.Future[list[float]]", collection_id: str,
    document_ids: list[str], multihop: bool, settings: Settings,
) -> list[NodeWithScore]:
    """Run the graph search. Any failure is logged and gives no candidates, never an error."""
    top_k = settings.graph_multihop_top_k if multihop else settings.graph_top_k
    with timed_stage("graph_search"):
        try:
            matches = await graph_search(
                store, await embedding, collection_id, document_ids, top_k, multihop, settings
            )
        except Exception as error:  # the graph is an extra source; vector and keyword still answer
            logger.warning("graph_branch_failed", error=type(error).__name__)
            return []
        record_step(output=_hits_view(matches))
        return matches


async def _vector_branch(
    store: AsyncChunkStore, embedding: "asyncio.Future[list[float]]", collection_id: str,
    document_ids: list[str], top_k: int, profile: EmbeddingProfile | None = None,
) -> list[NodeWithScore]:
    """Run the scoped nearest-chunk search with the question's embedding."""
    index = VECTOR_INDEX if profile is None else profile.index
    with timed_stage("vector_search"):
        matches = await store.vector_search(
            await embedding, collection_id, document_ids, top_k, index
        )
        record_step(output=_hits_view(matches))
        return matches


async def _keyword_branch(
    store: AsyncChunkStore, query: str, collection_id: str, document_ids: list[str], top_k: int,
) -> list[NodeWithScore]:
    """Run the scoped keyword search."""
    with timed_stage("keyword_search"):
        record_step(input=query)
        matches = await store.keyword_search(query, collection_id, document_ids, top_k)
        record_step(output=_hits_view(matches))
        return matches


def weighted_fusion(
    branches: list[list[NodeWithScore]], weights: list[float], top_k: int, rrf_k: int = 60
) -> list[NodeWithScore]:
    """Merge branches with weighted reciprocal rank fusion.

    A node at rank r (from 1) in a branch adds weight / (rrf_k + r). Ranks, not raw scores,
    are merged, so a node one branch ranks high keeps its place even when another branch's
    top scores are larger (min-max score fusion dropped graph-only finds; 2026-12-07). A node
    missing from a branch gets nothing from that branch. The weights and rrf_k are the knobs.
    """
    fused_scores: dict[str, float] = {}
    first_copy: dict[str, NodeWithScore] = {}
    for branch, weight in zip(branches, weights, strict=True):
        for rank, match in enumerate(branch, start=1):
            node_id = match.node.node_id
            fused_scores[node_id] = fused_scores.get(node_id, 0.0) + weight / (rrf_k + rank)
            first_copy.setdefault(node_id, match)
    ordered_ids = sorted(fused_scores, key=lambda node_id: fused_scores[node_id], reverse=True)
    return [
        NodeWithScore(node=first_copy[node_id].node, score=fused_scores[node_id])
        for node_id in ordered_ids[:top_k]
    ]


def to_passage(match: NodeWithScore) -> Passage:
    """Convert a retrieved node into the public passage model.

    Raises StaleIndexError for a chunk indexed under the older layout, which has no chunk ID,
    filename, or page.
    """
    meta = match.node.metadata
    try:
        return Passage(
            chunk_id=meta["chunk_id"], document_id=meta["source_document_id"],
            filename=meta["filename"], page=meta["page"], text=match.node.get_content(),
            score=match.get_score(), injection_risk=bool(meta.get("injection_risk", False)),
            chunk_index=meta.get("chunk_index"), document_title=meta.get("document_title") or "",
        )
    except KeyError as error:
        raise StaleIndexError(str(error)) from error


async def rerank_passages(
    passages: list[Passage], query: str, top_n: int, settings: Settings, multihop: bool = False,
) -> list[CitedPassage]:
    """Rerank, add neighbors to the best passages, then keep what fits in the text budget.

    Neighbors are added before the budget, so a top passage keeps its neighbors ahead of
    lower-ranked passages (2026-12-08). A multihop question uses NEIGHBOR_CHUNKS_MULTIHOP.
    Passages stay in rerank order for every question. Citation IDs follow the kept order.
    """
    by_id = _unique_by_chunk(passages)
    ranked = await _ranked(by_id, query, top_n, settings)
    return await _cited_with_neighbors(ranked, by_id, settings, multihop)


async def rerank_part_searches(
    searches: list[tuple[str, list[Passage]]], top_n: int, settings: Settings,
    multihop: bool = False,
) -> list[CitedPassage]:
    """Rerank each search against its own question, take the rankings in turn, add neighbors.

    searches[0] is the whole question and the rest are its parts (rag/retrieval/question_parts.py).
    Reranking a part's passages against the whole question cut them (N013, 2026-12-08), so each
    is ranked against its own question. The rankings are then taken in turn (each one's best,
    then each one's second, ...), without repeats, up to top_n, so every part's best passages
    reach the answer. A passage under RERANK_MIN_SCORE is dropped from its ranking first.
    """
    by_id: dict[str, Passage] = {}
    rankings = []
    for query, passages in searches:
        found = _unique_by_chunk(passages)
        for chunk_id, passage in found.items():
            by_id.setdefault(chunk_id, passage)
        if found:
            ranked = await _ranked(found, query, top_n, settings)
            rankings.append([m for m in ranked if m.get_score() >= settings.rerank_min_score])
    merged = take_in_turn(rankings, top_n)
    return await _cited_with_neighbors(merged, by_id, settings, multihop)


def take_in_turn(rankings: list[list[NodeWithScore]], limit: int) -> list[NodeWithScore]:
    """Merge rankings by taking one from each in turn, best first, skipping repeats."""
    merged: list[NodeWithScore] = []
    seen: set[str] = set()
    rounds = (match for row in zip_longest(*rankings) for match in row if match is not None)
    for match in rounds:
        if match.node.node_id not in seen:
            seen.add(match.node.node_id)
            merged.append(match)
    return merged[:limit]


async def _ranked(
    by_id: dict[str, Passage], query: str, top_n: int, settings: Settings
) -> list[NodeWithScore]:
    """Rerank the passages against the query, recorded as one rerank stage."""
    nodes = [
        NodeWithScore(node=TextNode(id_=chunk_id, text=passage.text), score=passage.score)
        for chunk_id, passage in by_id.items()
    ]
    with timed_stage("rerank"):
        record_step(input=query, metadata={"candidates": len(nodes)})
        ranked = await _run_rerank(nodes, query, top_n, settings)
        record_step(output=[_ranked_view(by_id[match.node.node_id], match) for match in ranked])
    return ranked


async def _cited_with_neighbors(
    ranked: list[NodeWithScore], by_id: dict[str, Passage], settings: Settings, multihop: bool,
) -> list[CitedPassage]:
    """Add neighbors to the best ranked passages, keep what fits the budget, and number them."""
    window = settings.neighbor_chunks_multihop if multihop else settings.neighbor_chunks
    neighbors = NeighborPostprocessor(
        settings=settings, store=get_async_chunk_store(settings), window=window
    )
    expanded = await neighbors.apostprocess_nodes(_with_metadata(ranked, by_id))
    for match in expanded:
        if match.node.node_id not in by_id:
            by_id[match.node.node_id] = to_passage(match)
    kept = _within_budget(expanded, by_id, settings)
    return [
        CitedPassage(
            source_id=index, passage=by_id[match.node.node_id], rerank_score=match.get_score(),
        )
        for index, match in enumerate(kept, start=1)
    ]


def _with_metadata(ranked: list[NodeWithScore], by_id: dict[str, Passage]) -> list[NodeWithScore]:
    """Return the ranked nodes with the document ID and chunk position the neighbor step reads."""
    result = []
    for match in ranked:
        passage = by_id[match.node.node_id]
        metadata = {
            "source_document_id": str(passage.document_id),
            "chunk_index": passage.chunk_index,
        }
        node = TextNode(id_=match.node.node_id, text=passage.text, metadata=metadata)
        result.append(NodeWithScore(node=node, score=match.get_score()))
    return result


def _within_budget(
    nodes: list[NodeWithScore], by_id: dict[str, Passage], settings: Settings
) -> list[NodeWithScore]:
    """Keep passages, best first, each with the neighbors that fit, up to the text cap.

    A passage and its neighbors (tagged NEIGHBOR_OF) form one group. Groups are taken in rank
    order; the walk stops at the first passage under RERANK_MIN_SCORE or over
    ANSWER_CONTEXT_MAX_CHARS. Neighbors closest to their passage are kept first; one that does
    not fit is left out. The best passage is always kept, so a question never reaches the
    model with no evidence.
    """
    kept: list[NodeWithScore] = []
    used = 0
    for head, group in _groups(nodes):
        size = _size(head, by_id)
        if kept and (
            head.get_score() < settings.rerank_min_score
            or used + size > settings.answer_context_max_chars
        ):
            break
        used += size
        fitting = _fitting(head, group, by_id, settings.answer_context_max_chars - used)
        used += sum(_size(match, by_id) for match in fitting)
        kept.extend(match for match in group if match is head or match in fitting)
    return kept


def _size(match: NodeWithScore, by_id: dict[str, Passage]) -> int:
    """Return the length of a node's passage text."""
    return len(by_id[match.node.node_id].text)


def _groups(nodes: list[NodeWithScore]) -> list[tuple[NodeWithScore, list[NodeWithScore]]]:
    """Return each passage with its group (itself and its tagged neighbors, in list order)."""
    heads = [match for match in nodes if NEIGHBOR_OF not in match.node.metadata]
    groups: dict[str, list[NodeWithScore]] = {match.node.node_id: [] for match in heads}
    for match in nodes:
        owner = match.node.metadata.get(NEIGHBOR_OF, match.node.node_id)
        if owner in groups:
            groups[owner].append(match)
    return [(head, groups[head.node.node_id]) for head in heads]


def _fitting(
    head: NodeWithScore, group: list[NodeWithScore], by_id: dict[str, Passage], room: int
) -> list[NodeWithScore]:
    """Return the group's neighbors that fit in the room left, closest to the passage first."""
    fitting = []
    for match in sorted(_neighbors(head, group), key=lambda match: _distance(head, match)):
        size = _size(match, by_id)
        if size <= room:
            fitting.append(match)
            room -= size
    return fitting


def _neighbors(head: NodeWithScore, group: list[NodeWithScore]) -> list[NodeWithScore]:
    """Return the group's members other than the passage itself."""
    return [match for match in group if match is not head]


def _distance(head: NodeWithScore, match: NodeWithScore) -> int:
    """Return how many chunk positions a neighbor is from its passage (0 when unknown)."""
    first = head.node.metadata.get("chunk_index")
    second = match.node.metadata.get("chunk_index")
    if first is None or second is None:
        return 0
    return abs(int(first) - int(second))


def _hits_view(matches: list[NodeWithScore]) -> list[dict[str, Any]]:
    """Search hits as a trace shows them: file, page, and score (the text is on rerank)."""
    return [
        {
            "filename": match.node.metadata.get("filename"),
            "page": match.node.metadata.get("page"), "score": match.get_score(),
        }
        for match in matches
    ]


def _ranked_view(passage: Passage, match: NodeWithScore) -> dict[str, Any]:
    """One reranked passage as a trace shows it: file, page, score, and text."""
    return {
        "filename": passage.filename, "page": passage.page, "rerank_score": match.get_score(),
        "text": passage.text,
    }


async def _run_rerank(
    nodes: list[NodeWithScore], query: str, top_n: int, settings: Settings
) -> list[NodeWithScore]:
    """Rank nodes with Vertex AI's ranking model. Raises RerankError on a failed call."""
    if not settings.google_cloud_project:
        raise RerankError("Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials to enable reranking.")
    reranker = AsyncVertexRerank(
        project=settings.google_cloud_project, top_n=top_n, model=settings.rerank_model,
        timeout_s=settings.rerank_timeout_s,
    )
    try:
        return await awith_backoff(
            lambda: reranker.apostprocess_nodes(nodes, query_str=query),
            settings.rerank_retry_attempts, settings.rerank_retry_base_s, on_retry=_rerank_retry,
        )
    except RERANK_ERRORS as error:
        raise RerankError("Vertex reranking request failed.") from error


def _rerank_retry(error: Exception) -> None:
    """Count and log a rerank call that is about to be retried (rate limit or network)."""
    if getattr(error, "code", None) == RATE_LIMITED:
        record_rate_limited(VERTEX_RANK_PROVIDER)
    record_provider_retry(VERTEX_RANK_PROVIDER)
    logger.warning("rerank_retry", error=type(error).__name__)


def _unique_by_chunk(passages: list[Passage]) -> dict[str, Passage]:
    """Map each chunk ID to its passage, dropping repeats with the same normalized text."""
    seen_text: dict[str, Passage] = {}
    for passage in passages:
        seen_text.setdefault(" ".join(passage.text.split()), passage)
    return {str(passage.chunk_id): passage for passage in seen_text.values()}


# Neighbor passages: add the chunks either side of each hit (LlamaIndex postprocessor).

DOCUMENT_KEY = "source_document_id"
# Metadata key on an added neighbor: the node ID of the passage it was added for.
NEIGHBOR_OF = "neighbor_of"


class NeighborPostprocessor(BaseNodePostprocessor):
    """Place each top node's neighboring chunks next to it, tagged with that node's ID."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    settings: Settings
    store: AsyncChunkStore
    # Chunks on each side; None means NEIGHBOR_CHUNKS (multihop questions pass a wider one).
    window: int | None = None

    @classmethod
    def class_name(cls) -> str:
        """Return the postprocessor's name."""
        return "NeighborPostprocessor"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Refuse a sync call: neighbors are read with the async driver (no threads)."""
        raise NotImplementedError("NeighborPostprocessor is async only; use apostprocess_nodes")

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Return the nodes with neighbors added beside the NEIGHBOR_TOP_N best short passages."""
        window = self.settings.neighbor_chunks if self.window is None else self.window
        top = self._needing_neighbors(nodes)
        if window == 0 or not top:
            return nodes
        with timed_stage("neighbors"):
            record_step(input={"passages": len(top), "window": window})
            found = await self._fetch(_wanted(top, nodes, window))
            merged = self._merge(nodes, found, window, {node.node.node_id for node in top})
            record_step(output={"added": len(merged) - len(nodes)})
        return merged

    def _needing_neighbors(self, nodes: list[NodeWithScore]) -> list[NodeWithScore]:
        """Return the NEIGHBOR_TOP_N best nodes shorter than NEIGHBOR_MAX_PASSAGE_CHARS."""
        limit = self.settings.neighbor_max_passage_chars
        return [
            node for node in nodes[: self.settings.neighbor_top_n]
            if len(node.node.get_content()) < limit
        ]

    async def _fetch(self, wanted: dict[str, set[int]]) -> dict[tuple[str, int], NodeWithScore]:
        """Load the wanted chunks, one query per document at the same time."""
        reads = [self.store.neighbors(doc, sorted(positions)) for doc, positions in wanted.items()]
        found: dict[tuple[str, int], NodeWithScore] = {}
        for document_id, chunks in zip(wanted, await gather_all(*reads), strict=True):
            for chunk in chunks:
                match = node_from_map(chunk)
                found[(document_id, int(match.node.metadata["chunk_index"]))] = match
        return found

    def _merge(
        self, nodes: list[NodeWithScore], found: dict[tuple[str, int], NodeWithScore], window: int,
        top_ids: set[str],
    ) -> list[NodeWithScore]:
        """Put each top node's found neighbors around it, each chunk once."""
        seen = {node.node.node_id for node in nodes}
        merged: list[NodeWithScore] = []
        for node in nodes:
            if node.node.node_id not in top_ids:
                merged.append(node)
                continue
            before, after = self._around(node, found, window)
            merged.extend(_tagged(before, node, seen))
            merged.append(node)
            merged.extend(_tagged(after, node, seen))
        return merged

    def _around(
        self, node: NodeWithScore, found: dict[tuple[str, int], NodeWithScore], window: int,
    ) -> tuple[list[NodeWithScore | None], list[NodeWithScore | None]]:
        """Return the found chunks before and after a top node, in document order."""
        document_id, position = _where(node)
        if position is None:
            return [], []
        before = [found.get((document_id, position - offset)) for offset in range(window, 0, -1)]
        after = [found.get((document_id, position + offset)) for offset in range(1, window + 1)]
        return before, after


def _tagged(
    chunks: list[NodeWithScore | None], parent: NodeWithScore, seen: set[str]
) -> list[NodeWithScore]:
    """Return the chunks not seen yet, scored like their passage and tagged with its node ID."""
    tagged = []
    for chunk in chunks:
        if chunk is None or chunk.node.node_id in seen:
            continue
        seen.add(chunk.node.node_id)
        chunk.node.metadata[NEIGHBOR_OF] = parent.node.node_id
        tagged.append(NodeWithScore(node=chunk.node, score=parent.get_score()))
    return tagged


def _where(node: NodeWithScore) -> tuple[str, int | None]:
    """Return the node's document ID and chunk position (None when it has no position)."""
    metadata = node.node.metadata
    position = metadata.get("chunk_index")
    return str(metadata.get(DOCUMENT_KEY, "")), None if position is None else int(position)


def _wanted(
    top: list[NodeWithScore], nodes: list[NodeWithScore], window: int
) -> dict[str, set[int]]:
    """Return the positions to fetch per document, leaving out chunks already in the nodes."""
    have = {_where(node) for node in nodes}
    wanted: dict[str, set[int]] = {}
    for node in top:
        document_id, position = _where(node)
        if position is None:
            continue
        for offset in range(-window, window + 1):
            if offset and (document_id, position + offset) not in have:
                wanted.setdefault(document_id, set()).add(position + offset)
    return wanted
