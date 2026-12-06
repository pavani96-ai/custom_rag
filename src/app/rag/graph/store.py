"""The Neo4j graph store. Chunks, vectors, BM25 and tables stay in OpenSearch and PostgreSQL."""

import threading

from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.graph_stores.neo4j.neo4j_property_graph import BASE_ENTITY_LABEL, BASE_NODE_LABEL

from app.config.settings import Settings

ENTITY_LABEL = BASE_ENTITY_LABEL
NODE_LABEL = BASE_NODE_LABEL

_lock = threading.Lock()
_stores: dict[tuple[str, str], Neo4jPropertyGraphStore] = {}


def get_graph_store(settings: Settings) -> Neo4jPropertyGraphStore:
    """Return this process's store for the configured server; one connection pool is reused."""
    key = (settings.neo4j_uri, settings.neo4j_user)
    with _lock:
        if key not in _stores:
            _stores[key] = Neo4jPropertyGraphStore(
                username=settings.neo4j_user,
                password=settings.neo4j_password.get_secret_value(),
                url=settings.neo4j_uri,
                refresh_schema=False,
            )
        return _stores[key]


def delete_document_graph(store: Neo4jPropertyGraphStore, document_id: str) -> None:
    """Delete a document's chunk nodes, then entities that no chunk mentions any more."""
    store.structured_query(
        "MATCH (d:GraphDocument {id: $document_id}) DETACH DELETE d",
        param_map={"document_id": document_id},
    )
    store.structured_query(
        "MATCH (c:Chunk {source_document_id: $document_id}) DETACH DELETE c",
        param_map={"document_id": document_id},
    )
    store.structured_query(
        "MATCH (c:Community {document_id: $document_id}) DETACH DELETE c",
        param_map={"document_id": document_id},
    )
    store.structured_query(
        f"MATCH (e:`{ENTITY_LABEL}`) WHERE NOT (e)<-[:MENTIONS]-(:Chunk) DETACH DELETE e"
    )


def stored_identity(store: Neo4jPropertyGraphStore, document_id: str) -> str | None:
    """Return the identity hash of the document's finished graph, or None when it has none."""
    rows = store.structured_query(
        "MATCH (d:GraphDocument {id: $document_id}) RETURN d.identity AS identity",
        param_map={"document_id": document_id},
    )
    return rows[0]["identity"] if rows else None


def save_identity(store: Neo4jPropertyGraphStore, document_id: str, identity: str) -> None:
    """Mark the document's graph finished for this identity (written last, after all links)."""
    store.structured_query(
        "MERGE (d:GraphDocument {id: $document_id}) SET d.identity = $identity",
        param_map={"document_id": document_id, "identity": identity},
    )
