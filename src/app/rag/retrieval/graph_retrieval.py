"""Graph branch of retrieval: chunks that mention the entities a question is about.

The question's embedding finds the closest entities in the graph (the seeds), and the chunks
that mention a seed are the candidates. A multihop question also takes chunks that share an
entity with those chunks (one more hop). Everything is in Neo4j: the chunk text sits on the
chunk nodes, and every query is scoped to the question's collection and documents. No model
call is made at query time.
"""

from llama_index.core.schema import NodeWithScore
from llama_index.graph_stores.neo4j.neo4j_property_graph import (
    BASE_ENTITY_LABEL,
    VECTOR_INDEX_NAME,
)

from app.config.settings import Settings
from app.rag.storage.chunk_store import AsyncChunkStore, node_from_map

# Entities named by more chunks than this are too common to link chunks (hop two skips them).
HUB_MENTIONS = 30

SEED_QUERY = """
CALL db.index.vector.queryNodes($index, $limit, $embedding) YIELD node
RETURN node.id AS id
"""

DIRECT_QUERY = f"""
MATCH (c:Chunk)-[:MENTIONS]->(e:`{BASE_ENTITY_LABEL}`)
WHERE e.id IN $seeds AND c.collection_id = $collection_id
  AND c.source_document_id IN $document_ids
RETURN c.id AS id, toFloat(count(DISTINCT e)) AS score
ORDER BY score DESC LIMIT $limit
"""
SECOND_HOP_QUERY = f"""
MATCH (c:Chunk)-[:MENTIONS]->(e:`{BASE_ENTITY_LABEL}`)<-[:MENTIONS]-(n:Chunk)
WHERE c.id IN $chunk_ids AND NOT n.id IN $chunk_ids
  AND n.collection_id = $collection_id AND n.source_document_id IN $document_ids
  AND COUNT {{ (e)<-[:MENTIONS]-() }} <= $hub
WITH n, toFloat(count(DISTINCT e)) AS shared
RETURN n.id AS id, shared / (shared + 1.0) AS score
ORDER BY score DESC LIMIT $limit
"""


async def graph_search(
    store: AsyncChunkStore, embedding: list[float], collection_id: str, document_ids: list[str],
    top_k: int, multihop: bool, settings: Settings,
) -> list[NodeWithScore]:
    """Return up to top_k chunks found through the graph, best first. [] when no entity matches."""
    seeds = await seed_entities(store, embedding, settings)
    if not seeds:
        return []
    scored = await ranked_chunk_ids(store, seeds, collection_id, document_ids, top_k, multihop)
    return await load_chunk_nodes(store, scored, collection_id, document_ids)


async def seed_entities(
    store: AsyncChunkStore, embedding: list[float], settings: Settings, limit: int | None = None
) -> list[str]:
    """Return the IDs of the entities closest in meaning to the question (GRAPH_SEED_ENTITIES,
    or `limit`)."""
    rows = await store.run(
        SEED_QUERY, index=VECTOR_INDEX_NAME, embedding=embedding,
        limit=limit or settings.graph_seed_entities,
    )
    return [row["id"] for row in rows]


async def ranked_chunk_ids(
    store: AsyncChunkStore, seeds: list[str], collection_id: str, document_ids: list[str],
    limit: int, multihop: bool,
) -> list[tuple[str, float]]:
    """Return (chunk id, score): chunks naming seeds first, then (multihop) one more hop."""
    scope = {"collection_id": collection_id, "document_ids": document_ids, "limit": limit}
    direct = await store.run(DIRECT_QUERY, seeds=seeds, **scope)
    found = [(row["id"], row["score"]) for row in direct]
    if not multihop or not found:
        return found
    params = {"chunk_ids": [chunk_id for chunk_id, _ in found], "hub": HUB_MENTIONS, **scope}
    second = await store.run(SECOND_HOP_QUERY, **params)
    return (found + [(row["id"], row["score"]) for row in second])[:limit]


async def load_chunk_nodes(
    store: AsyncChunkStore, scored: list[tuple[str, float]], collection_id: str,
    document_ids: list[str],
) -> list[NodeWithScore]:
    """Load the scored chunks (same scope as the other branches), in score order."""
    if not scored:
        return []
    chunks = await store.by_ids([chunk_id for chunk_id, _ in scored], collection_id, document_ids)
    return [
        node_from_map(chunks[chunk_id], score) for chunk_id, score in scored if chunk_id in chunks
    ]
