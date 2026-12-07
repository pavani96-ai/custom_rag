"""Community summaries over a whole collection's knowledge graph (LlamaIndex GraphRAG v2 way).

As in the LlamaIndex GraphRAG cookbook (GraphRAGStore.build_communities), the collection's
entities and the relations between them form one graph; the Leiden method (networkx, seeded)
groups them into communities, and the small model writes one report per community from its
relations and the chunks that name its members. A community can join entities from several
documents, so broad and thematic questions can connect them (rag/graph/broad_search.py).

Scope: only relations whose source chunk (LlamaIndex's triplet_source_id) is in the collection
are used, so text from another collection never reaches a report. Each :Community node keeps
its members and the documents its passages came from; queries use only communities whose
documents are all still ready.
Rebuilt only when the collection's set of document graphs (their identities) changes.
"""

import contextvars
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import networkx as nx
from llama_index.core.llms import LLM
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.graph.search import load_chunk_nodes
from app.rag.prompts.prompts import REPORT_PROMPT
from app.rag.providers.llm import build_llm
from app.rag.storage.graph_store import ENTITY_LABEL, get_graph_store
from app.utils.fingerprint import fingerprint_parts

logger = get_logger(__name__)
COMMUNITY_LABEL = "Community"
COLLECTION_SCOPE = "collection"
STATE_LABEL = "CollectionCommunities"
# Bump when the grouping or the report prompt changes, so stored reports rebuild.
COLLECTION_COMMUNITY_VERSION = "1"
MAX_RELATION_LINES = 60
MAX_MEMBERS_STORED = 400

EDGES_QUERY = f"""
MATCH (a:`{ENTITY_LABEL}`)-[r]->(b:`{ENTITY_LABEL}`)
WHERE a <> b AND r.triplet_source_id IS NOT NULL
MATCH (source:Chunk {{id: r.triplet_source_id}})
WHERE source.collection_id = $collection_id
RETURN a.id AS source, type(r) AS label, b.id AS target
"""
MENTIONS_QUERY = f"""
MATCH (c:Chunk {{collection_id: $collection_id}})-[:MENTIONS]->(e:`{ENTITY_LABEL}`)
RETURN c.id AS chunk, c.source_document_id AS document, e.id AS entity
"""
GRAPHS_QUERY = """
MATCH (c:Chunk {collection_id: $collection_id})
WITH DISTINCT c.source_document_id AS document_id
MATCH (d:GraphDocument {id: document_id})
RETURN d.id AS document_id, d.identity AS identity ORDER BY document_id
"""


def collection_edges(store: Any, collection_id: str) -> list[tuple[str, str, str]]:
    """Return (entity, relation, entity) triples written from this collection's chunks."""
    rows = store.structured_query(EDGES_QUERY, param_map={"collection_id": collection_id})
    return [(row["source"], row["label"], row["target"]) for row in rows or []]


def collection_mentions(store: Any, collection_id: str) -> list[tuple[str, str, str]]:
    """Return (chunk id, document id, entity id) for every entity a collection chunk names."""
    rows = store.structured_query(MENTIONS_QUERY, param_map={"collection_id": collection_id})
    return [(row["chunk"], row["document"], row["entity"]) for row in rows or []]


def collection_identity(store: Any, collection_id: str, settings: Settings) -> str:
    """Hash the collection's document graph identities and the settings that shape reports."""
    rows = store.structured_query(GRAPHS_QUERY, param_map={"collection_id": collection_id})
    shape = [
        COLLECTION_COMMUNITY_VERSION, settings.gemini_summary_model,
        settings.graph_community_min_size, settings.graph_collection_community_max,
        settings.graph_community_report_words,
    ]
    graphs = [f"{row['document_id']}:{row['identity']}" for row in rows or []]
    return fingerprint_parts([str(part) for part in shape] + graphs)


def summarize_community(
    llm: LLM, members: list[str], lines: list[str], passages: list[str], words: int = 120
) -> str:
    """Ask the small model for one community's report of at most `words` words."""
    prompt = REPORT_PROMPT.format(
        words=words, entities=", ".join(members[:40]), relations="\n".join(lines) or "(none)",
        passages="\n---\n".join(passages) or "(none)",
    )
    return str(llm.complete(prompt).text).strip()


def leiden_communities(
    edges: list[tuple[str, str, str]], min_size: int, max_count: int
) -> list[list[str]]:
    """Group the entities with Leiden (seeded); keep the largest, min_size members or more.

    Modularity, as in GraphRAG's Leiden; networkx's default (CPM) leaves mostly single nodes.
    """
    graph = nx.Graph()
    graph.add_edges_from((source, target) for source, _, target in edges)
    if graph.number_of_nodes() == 0:
        return []
    groups = nx.community.leiden_communities(graph, seed=7, metric="modularity")
    kept = [sorted(group) for group in groups if len(group) >= min_size]
    kept.sort(key=lambda members: (-len(members), members[0]))
    return kept[:max_count]


def community_sources(
    members: list[str], mentions: list[tuple[str, str, str]], max_chunks: int
) -> tuple[list[str], list[str]]:
    """Return the chunk IDs that name the most members (best first) and their document IDs."""
    inside = set(members)
    hits = Counter(chunk for chunk, _, entity in mentions if entity in inside)
    best = [chunk_id for chunk_id, _ in hits.most_common(max_chunks)]
    document_of = {chunk: document for chunk, document, _ in mentions}
    return best, sorted({document_of[chunk_id] for chunk_id in best})


def relation_lines(members: list[str], edges: list[tuple[str, str, str]]) -> list[str]:
    """Return the relations inside the community as short text lines (capped)."""
    inside = set(members)
    lines = [f"{a} {label.lower()} {b}" for a, label, b in edges if a in inside and b in inside]
    return sorted(set(lines))[:MAX_RELATION_LINES]


def stored_collection_identity(store: Any, collection_id: str) -> str | None:
    """Return the identity the collection's communities were built for, or None."""
    rows = store.structured_query(
        f"MATCH (s:`{STATE_LABEL}` {{collection_id: $collection_id}}) "
        "RETURN s.identity AS identity",
        param_map={"collection_id": collection_id},
    )
    return rows[0]["identity"] if rows else None


def write_collection_communities(
    store: Any, collection_id: str, identity: str, reports: list[dict[str, Any]]
) -> None:
    """Replace the collection's communities with these reports, then record the identity."""
    store.structured_query(
        f"""
        MATCH (c:`{COMMUNITY_LABEL}` {{collection_id: $collection_id, scope: $scope}})
        DETACH DELETE c
        """,
        param_map={"collection_id": collection_id, "scope": COLLECTION_SCOPE},
    )
    store.structured_query(
        f"""
        UNWIND $rows AS row
        CREATE (c:`{COMMUNITY_LABEL}` {{id: row.id, collection_id: $collection_id,
            scope: $scope, size: row.size, members: row.members,
            document_ids: row.document_ids, text: row.text, version: $version}})
        """,
        param_map={
            "rows": reports, "collection_id": collection_id, "scope": COLLECTION_SCOPE,
            "version": COLLECTION_COMMUNITY_VERSION,
        },
    )
    store.structured_query(
        f"MERGE (s:`{STATE_LABEL}` {{collection_id: $collection_id}}) SET s.identity = $identity",
        param_map={"collection_id": collection_id, "identity": identity},
    )


def build_collection_communities(search: OpenSearch, settings: Settings, collection_id: str) -> str:
    """Build the collection's community reports unless they match its graphs.

    Returns "built", "unchanged" (no model calls), or "no_graph" (no relations in scope).
    """
    store = get_graph_store(settings)
    identity = collection_identity(store, collection_id, settings)
    if stored_collection_identity(store, collection_id) == identity:
        return "unchanged"
    edges = collection_edges(store, collection_id)
    if not edges:
        write_collection_communities(store, collection_id, identity, [])
        return "no_graph"
    mentions = collection_mentions(store, collection_id)
    groups = leiden_communities(
        edges, settings.graph_community_min_size, settings.graph_collection_community_max
    )
    with timed_stage("graph_collection_communities"):
        reports = _write_reports(search, settings, collection_id, groups, edges, mentions)
    write_collection_communities(store, collection_id, identity, reports)
    logger.info(
        "graph_collection_communities_built", collection_id=collection_id, communities=len(reports)
    )
    return "built"


def _write_reports(
    search: OpenSearch, settings: Settings, collection_id: str, groups: list[list[str]],
    edges: list[tuple[str, str, str]], mentions: list[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Ask the small model for one report per community, in parallel; drop failed ones."""
    llm = build_llm(settings, model=settings.gemini_summary_model)

    def report(numbered: tuple[int, list[str]]) -> dict[str, Any] | None:
        """Write one community's report (runs in a worker thread)."""
        number, members = numbered
        chunk_ids, document_ids = community_sources(
            members, mentions, settings.graph_community_chunks
        )
        nodes = load_chunk_nodes(
            search, [(chunk_id, 1.0) for chunk_id in chunk_ids], collection_id, document_ids,
            settings,
        )
        passages = [n.node.get_content()[: settings.graph_community_chunk_chars] for n in nodes]
        try:
            text = summarize_community(
                llm, members, relation_lines(members, edges), passages,
                settings.graph_community_report_words,
            )
        except Exception as error:  # one bad model reply must not lose the other reports
            logger.warning("graph_collection_report_failed", error=str(error)[:200])
            return None
        if not text or not document_ids:
            return None
        return {
            "id": f"{collection_id}:{number}", "size": len(members),
            "members": members[:MAX_MEMBERS_STORED], "document_ids": document_ids, "text": text,
        }

    context = contextvars.copy_context()
    with (
        llm_stage("graph_collection_community"),
        ThreadPoolExecutor(settings.graph_global_workers) as pool,
    ):
        results = list(pool.map(lambda item: context.copy().run(report, item), enumerate(groups)))
    return [result for result in results if result is not None]
