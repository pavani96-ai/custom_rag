"""Graph branch of retrieval: chunks that mention the entities a question is about.

The question is embedded, the closest entities in the graph are the seeds, and the chunks that
mention a seed are the candidates. A multihop question also takes chunks that share an entity
with those chunks (one more hop). Neo4j only returns chunk IDs; the chunk text comes from
OpenSearch, filtered to the question's collection and documents, so scope is enforced twice.
No model call is made at query time.
"""

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.graph_stores.types import PropertyGraphStore
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.graph_stores.neo4j.neo4j_property_graph import BASE_ENTITY_LABEL
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.observability import get_logger
from app.rag.ingestion.keyword import hit_to_node
from app.rag.providers.embedder import JinaEmbedder
from app.rag.providers.llm import JinaLlamaEmbedding
from app.rag.storage.graph_store import get_graph_store

logger = get_logger(__name__)
# Entities named by more chunks than this are too common to link chunks (hop two skips them).
HUB_MENTIONS = 30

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


def graph_search(client: OpenSearch,query: str,collection_id: str,
    document_ids: list[str],top_k: int,multihop: bool,settings: Settings,
) -> list[NodeWithScore]:

    """Return up to top_k chunks found through the graph, best first. [] when no entity matches."""

    store = get_graph_store(settings)
    seeds = seed_entities(store, query, settings)
    if not seeds:
        return []
    scored = ranked_chunk_ids(store, seeds, collection_id, document_ids, top_k, multihop)
    return load_chunk_nodes(client, scored, collection_id, document_ids, settings)


def seed_entities(
    store: PropertyGraphStore, query: str, settings: Settings, limit: int | None = None
) -> list[str]:
    """Return the IDs of the entities closest in meaning to the question (GRAPH_SEED_ENTITIES,
    or `limit`)."""
    embedding = _query_embedder(settings).get_query_embedding(query)
    top_k = limit or settings.graph_seed_entities
    nodes, _ = store.vector_query(
        VectorStoreQuery(query_embedding=embedding, similarity_top_k=top_k)
    )
    return [node.id for node in nodes]


def ranked_chunk_ids(
    store: PropertyGraphStore, seeds: list[str], collection_id: str, document_ids: list[str],
    limit: int, multihop: bool,
) -> list[tuple[str, float]]:
    """Return (chunk id, score): chunks naming seeds first, then (multihop) one more hop."""
    scope = {"collection_id": collection_id, "document_ids": document_ids, "limit": limit}
    direct = store.structured_query(DIRECT_QUERY, param_map={"seeds": seeds, **scope}) or []
    found = [(row["id"], row["score"]) for row in direct]
    if not multihop or not found:
        return found
    params = {"chunk_ids": [chunk_id for chunk_id, _ in found], "hub": HUB_MENTIONS, **scope}
    second = store.structured_query(SECOND_HOP_QUERY, param_map=params) or []
    return (found + [(row["id"], row["score"]) for row in second])[:limit]


def load_chunk_nodes(
    client: OpenSearch, scored: list[tuple[str, float]], collection_id: str,
    document_ids: list[str], settings: Settings,
) -> list[NodeWithScore]:
    """Load the chunks from OpenSearch (same scope filter as the other branches), in score order."""
    if not scored:
        return []
    body = {
        "size": len(scored),
        "query": {
            "bool": {
                "filter": [
                    {"ids": {"values": [chunk_id for chunk_id, _ in scored]}},
                    {"term": {"metadata.collection_id.keyword": collection_id}},
                    {"terms": {"metadata.source_document_id.keyword": document_ids}},
                ]
            }
        },
    }
    hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
    by_id = {hit["_id"]: hit_to_node(hit, settings.opensearch_text_field) for hit in hits}
    return [
        NodeWithScore(node=by_id[chunk_id].node, score=score)
        for chunk_id, score in scored
        if chunk_id in by_id
    ]


def _query_embedder(settings: Settings) -> BaseEmbedding:
    """Embed a question the way entity names were embedded (Jina query task)."""
    query = JinaEmbedder(settings, "retrieval.query")
    return JinaLlamaEmbedding(
        query, query, settings.embed_batch_size, settings.jina_embedding_model
    )
