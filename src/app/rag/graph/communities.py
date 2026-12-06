"""Community summaries of a document's knowledge graph (the index of GraphRAG global search).

The entities a document's chunks mention are linked by the relations the extractor wrote.
networkx's Louvain method groups them into communities; a small model writes one short summary
per community from its entities, relations and the chunks that mention them. The summaries are
stored as :Community nodes (scoped by document_id and collection_id) and read by global search
(rag/graph/global_search.py). Built once, after the graph, and rebuilt when the version changes.
"""

import contextvars
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import networkx as nx
from llama_index.core.llms import LLM

from app.config.settings import Settings
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.rag.graph.store import ENTITY_LABEL, get_graph_store
from app.rag.providers.llm import build_llm

logger = get_logger(__name__)
COMMUNITY_LABEL = "Community"
# Bump when the grouping or the summary prompt changes, so stored summaries rebuild.
COMMUNITY_VERSION = "1"
MAX_RELATION_LINES = 60
MAX_CHUNKS = 6
CHUNK_CHARS = 700
SUMMARY_PROMPT = (
    "Write a report of 120 words or fewer about one group of related entities from a document. "
    "Use only the facts below. Name the people, places, objects and events, say how they relate "
    "and what happens to them. Do not add anything else.\n\n"
    "Entities: {entities}\n\nRelations:\n{relations}\n\nPassages:\n{passages}\n\nReport:"
)


def document_edges(store: Any, document_id: str) -> list[tuple[str, str, str]]:
    """Return (entity, relation, entity) triples among the entities this document's chunks name."""
    rows = store.structured_query(
        f"""
        MATCH (:Chunk {{source_document_id: $document_id}})-[:MENTIONS]->(a:`{ENTITY_LABEL}`)
        WITH DISTINCT a
        MATCH (a)-[r]->(b:`{ENTITY_LABEL}`)
        WHERE (b)<-[:MENTIONS]-(:Chunk {{source_document_id: $document_id}}) AND a <> b
        RETURN a.id AS source, type(r) AS label, b.id AS target
        """,
        param_map={"document_id": document_id},
    )
    return [(row["source"], row["label"], row["target"]) for row in rows]


def find_communities(
    edges: list[tuple[str, str, str]], min_size: int, max_count: int
) -> list[list[str]]:
    """Group the entities with Louvain (seeded); keep the largest communities, min_size or more."""
    graph = nx.Graph()
    graph.add_edges_from((source, target) for source, _, target in edges)
    groups = nx.community.louvain_communities(graph, seed=7)
    kept = [sorted(group) for group in groups if len(group) >= min_size]
    kept.sort(key=lambda members: (-len(members), members[0]))
    return kept[:max_count]


def document_mentions(store: Any, document_id: str) -> list[tuple[str, str]]:
    """Return (chunk id, entity id) for every entity a chunk of the document names."""
    rows = store.structured_query(
        f"""
        MATCH (c:Chunk {{source_document_id: $document_id}})-[:MENTIONS]->(e:`{ENTITY_LABEL}`)
        RETURN c.id AS chunk, e.id AS entity
        """,
        param_map={"document_id": document_id},
    )
    return [(row["chunk"], row["entity"]) for row in rows]


def community_facts(
    members: list[str],
    edges: list[tuple[str, str, str]],
    mentions: list[tuple[str, str]],
    chunks: list[tuple[str, str]],
) -> tuple[list[str], list[str], float]:
    """Return a community's relation lines, its best passages, and where it sits in the document.

    Passage text comes from the OpenSearch chunks (already indexed; nothing is re-chunked). The
    position is the mean chunk order of its mentions, from 0 (start) to 1 (end).
    """
    inside = set(members)
    lines = [f"{a} {label.lower()} {b}" for a, label, b in edges if a in inside and b in inside]
    order = {chunk_id: number for number, (chunk_id, _) in enumerate(chunks)}
    hits = Counter(chunk for chunk, entity in mentions if entity in inside and chunk in order)
    best = [chunk_id for chunk_id, _ in hits.most_common(MAX_CHUNKS)]
    text = dict(chunks)
    passages = [text[chunk_id][:CHUNK_CHARS] for chunk_id in best]
    total = sum(hits.values()) or 1
    position = sum(order[c] * n for c, n in hits.items()) / total / max(len(chunks) - 1, 1)
    return lines[:MAX_RELATION_LINES], passages, round(position, 3)


def summarize_community(llm: LLM, members: list[str], lines: list[str], passages: list[str]) -> str:
    """Ask the small model for one community's report."""
    prompt = SUMMARY_PROMPT.format(
        entities=", ".join(members[:40]),
        relations="\n".join(lines) or "(none)",
        passages="\n---\n".join(passages) or "(none)",
    )
    return str(llm.complete(prompt).text).strip()


def write_communities(
    store: Any, document_id: str, collection_id: str, reports: list[tuple[int, float, str]]
) -> None:
    """Replace the document's :Community nodes with these (size, position, report) rows."""
    store.structured_query(
        f"MATCH (c:`{COMMUNITY_LABEL}` {{document_id: $document_id}}) DETACH DELETE c",
        param_map={"document_id": document_id},
    )
    rows = [
        {"id": f"{document_id}:{number}", "size": size, "position": position, "text": text}
        for number, (size, position, text) in enumerate(reports)
    ]
    store.structured_query(
        f"""
        UNWIND $rows AS row
        CREATE (c:`{COMMUNITY_LABEL}` {{id: row.id, document_id: $document_id,
            collection_id: $collection_id, size: row.size, position: row.position,
            text: row.text,
            version: $version}})
        """,
        param_map={
            "rows": rows,
            "document_id": document_id,
            "collection_id": collection_id,
            "version": COMMUNITY_VERSION,
        },
    )


def has_communities(store: Any, document_id: str) -> bool:
    """True when the document has stored community summaries of the current version."""
    rows = store.structured_query(
        f"""
        MATCH (c:`{COMMUNITY_LABEL}` {{document_id: $document_id, version: $version}})
        RETURN count(c) AS n
        """,
        param_map={"document_id": document_id, "version": COMMUNITY_VERSION},
    )
    return bool(rows) and rows[0]["n"] > 0


def load_communities(settings: Settings, document_id: str) -> list[str]:
    """Return the document's community summaries in document order ([] when none).

    The largest communities are kept (GRAPH_COMMUNITY_MAX); each report starts with where in the
    document its passages sit, so the merging call can order events.
    """
    rows = get_graph_store(settings).structured_query(
        f"""
        MATCH (c:`{COMMUNITY_LABEL}` {{document_id: $document_id, version: $version}})
        WITH c ORDER BY c.size DESC LIMIT $limit
        RETURN c.text AS text, c.position AS position ORDER BY c.position
        """,
        param_map={
            "document_id": document_id,
            "version": COMMUNITY_VERSION,
            "limit": settings.graph_community_max,
        },
    )
    return [f"(about {round(row['position'] * 100)}% into the document) {row['text']}"
            for row in rows]


def build_communities(
    settings: Settings, document_id: str, collection_id: str, chunks: list[tuple[str, str]]
) -> int:
    """Build and store the document's community summaries unless they exist; return the count.

    `chunks` are the document's (id, text) pairs from OpenSearch, in document order; the graph's
    Chunk nodes carry the same IDs, so no chunk is built or embedded again.
    """
    store = get_graph_store(settings)
    if has_communities(store, document_id):
        return 0
    edges = document_edges(store, document_id)
    mentions = document_mentions(store, document_id)
    groups = find_communities(
        edges, settings.graph_community_min_size, settings.graph_community_max
    )
    llm = build_llm(settings, model=settings.gemini_summary_model)

    def report(members: list[str]) -> tuple[int, float, str]:
        """Summarize one community (runs in a worker thread)."""
        lines, passages, position = community_facts(members, edges, mentions, chunks)
        return len(members), position, summarize_community(llm, members, lines, passages)

    context = contextvars.copy_context()
    with llm_stage("graph_community"), ThreadPoolExecutor(settings.graph_global_workers) as pool:
        reports = list(pool.map(lambda members: context.copy().run(report, members), groups))
    write_communities(store, document_id, collection_id, [r for r in reports if r[2]])
    logger.info("graph_communities_built", document_id=document_id, communities=len(reports))
    return len(reports)
