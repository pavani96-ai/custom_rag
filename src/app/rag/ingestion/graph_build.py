"""Build a document's knowledge graph once, after indexing.

LlamaIndex's PropertyGraphIndex does the work: a small model reads each chunk and writes
(entity, relation, entity) paths (SimpleLLMPathExtractor), and the index stores the chunk and
its entities in Neo4j. Only the entity names are embedded (so a question can find entities by
meaning); chunk text is not, because the chunk vectors live on the chunk nodes (chunk_store.py).
Every chunk node carries collection_id and source_document_id; searches filter on them.

LlamaIndex writes a chunk-to-entity MENTIONS link only when it first inserts an entity, so a
second chunk that names the same entity would get no link. MentionRecorder remembers every
(chunk, entity) pair during extraction and link_mentions writes the missing links.
"""

import re
from typing import Any

from llama_index.core import PropertyGraphIndex
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
from llama_index.core.schema import BaseNode, TextNode, TransformComponent
from llama_index.graph_stores.neo4j.neo4j_property_graph import BASE_ENTITY_LABEL, BASE_NODE_LABEL
from pydantic import PrivateAttr

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage
from app.observability.tracing import timed_stage
from app.rag.providers.embedder import VertexEmbedder
from app.rag.providers.llm import VertexLlamaEmbedding, build_llm
from app.rag.storage import graph_store
from app.rag.storage.chunk_store import ChunkStore
from app.utils.fingerprint import fingerprint, fingerprint_parts

logger = get_logger(__name__)
LINK_BATCH = 500
# Bump when the extraction settings or the entity naming below change, so graphs rebuild.
GRAPH_VERSION = "2"


def normalize_name(name: str) -> str:
    """Return the entity name lower-cased with single spaces, so spelling variants merge."""
    return re.sub(r"\s+", " ", name).strip().casefold()


class NormalizeEntities(TransformComponent):
    """Rename every entity (and relation end) to its normalized name before it is stored.

    An entity's ID is its name, so "Sherlock  Holmes" and "sherlock holmes" become one node.
    An entity or relation whose name is empty after that is dropped: Vertex returns no vector for
    an empty text, which failed the whole embedding batch (2026-12-10).
    """

    def __call__(self, nodes: list[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Normalize the entity and relation names the extractor put in each node's metadata."""
        for node in nodes:
            for entity in node.metadata.get(KG_NODES_KEY, []):
                entity.name = normalize_name(entity.name)
            for relation in node.metadata.get(KG_RELATIONS_KEY, []):
                relation.source_id = normalize_name(relation.source_id)
                relation.target_id = normalize_name(relation.target_id)
            drop_empty_names(node)
        return nodes


def drop_empty_names(node: BaseNode) -> None:
    """Remove the node's entities, and relations with an end, whose normalized name is empty."""
    entities = node.metadata.get(KG_NODES_KEY)
    if entities is not None:
        node.metadata[KG_NODES_KEY] = [entity for entity in entities if entity.name]
    relations = node.metadata.get(KG_RELATIONS_KEY)
    if relations is not None:
        node.metadata[KG_RELATIONS_KEY] = [
            relation for relation in relations if relation.source_id and relation.target_id
        ]


def graph_identity(chunks: list[tuple[str, str]], model: str, max_paths: int) -> str:
    """Hash the ordered chunk IDs and texts, the model, and the settings that shape the graph."""
    texts = [part for chunk_id, text in chunks for part in (chunk_id, fingerprint(text))]
    return fingerprint_parts([model, str(GRAPH_VERSION), str(max_paths), *texts])


class MentionRecorder(TransformComponent):
    """Pass nodes through unchanged and remember which entities each chunk mentions."""

    _pairs: list[tuple[str, str]] = PrivateAttr(default_factory=list)

    def __call__(self, nodes: list[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Record (chunk id, entity id) for every entity the extractor found in a chunk."""
        for node in nodes:
            for entity in node.metadata.get(KG_NODES_KEY, []):
                self._pairs.append((node.node_id, entity.id))
            for relation in node.metadata.get(KG_RELATIONS_KEY, []):
                self._pairs.append((node.node_id, relation.source_id))
                self._pairs.append((node.node_id, relation.target_id))
        return nodes

    @property
    def pairs(self) -> list[tuple[str, str]]:
        """The distinct (chunk id, entity id) pairs seen so far."""
        return sorted(set(self._pairs))


def graph_model(settings: Settings) -> str:
    """Return the model that reads chunks for entities: GRAPH_EXTRACT_MODEL, else the small one."""
    return settings.graph_extract_model or settings.gemini_summary_model


def chunk_nodes(
    chunks: list[tuple[str, str]], document_id: str, collection_id: str
) -> list[TextNode]:
    """Wrap the document's chunks as nodes with the scope fields the searches filter on."""
    metadata = {"collection_id": collection_id, "source_document_id": document_id}
    return [
        TextNode(
            id_=chunk_id, text=text, metadata=dict(metadata),
            excluded_embed_metadata_keys=list(metadata), excluded_llm_metadata_keys=list(metadata),
        )
        for chunk_id, text in chunks
    ]


def link_mentions(settings: Settings, pairs: list[tuple[str, str]]) -> None:
    """Write a MENTIONS link from each chunk to each entity it names (idempotent)."""
    store = graph_store.get_graph_store(settings)
    rows = [{"chunk": chunk_id, "entity": entity_id} for chunk_id, entity_id in pairs]
    for start in range(0, len(rows), LINK_BATCH):
        store.structured_query(
            f"""
            UNWIND $rows AS row
            MATCH (c:`{BASE_NODE_LABEL}` {{id: row.chunk}})
            MATCH (e:`{BASE_ENTITY_LABEL}` {{id: row.entity}})
            MERGE (c)-[:MENTIONS]->(e)
            """,
            param_map={"rows": rows[start : start + LINK_BATCH]},
        )


def embed_entities(store: Any, embedder: VertexEmbedder, names: list[str], batch: int) -> None:
    """Embed the entity names (short strings) and store each vector on its Neo4j entity node."""
    unique = sorted(set(names))
    for start in range(0, len(unique), batch):
        part = unique[start : start + batch]
        rows = [{"id": n, "embedding": v} for n, v in zip(part, embedder.embed(part), strict=True)]
        store.structured_query(
            f"""
            UNWIND $rows AS row
            MATCH (e:{BASE_ENTITY_LABEL} {{id: row.id}})
            CALL db.create.setNodeVectorProperty(e, 'embedding', row.embedding)
            RETURN count(*)
            """,
            param_map={"rows": rows},
        )


def build_document_graph(
    chunk_store: ChunkStore, settings: Settings, document_id: str, collection_id: str
) -> str:
    """Build the document's graph from its chunks, unless the stored one matches them.

    Returns "built", "unchanged" (same chunks, model and settings: no model calls), or "no_chunks".
    """
    chunks = chunk_store.all_chunks(document_id, skip_references=True)
    if not chunks:
        return "no_chunks"
    store = graph_store.get_graph_store(settings)
    identity = graph_identity(chunks, graph_model(settings), settings.graph_max_paths_per_chunk)
    if graph_store.stored_identity(store, document_id) == identity:
        return "unchanged"
    graph_store.delete_document_graph(store, document_id)
    recorder = MentionRecorder()
    extractor = SimpleLLMPathExtractor(
        llm=build_llm(settings, model=graph_model(settings), fallback=False),
        max_paths_per_chunk=settings.graph_max_paths_per_chunk,
    )
    passage = VertexEmbedder(settings, "document")
    embedder = VertexLlamaEmbedding(
        passage, VertexEmbedder(settings, "query"), settings.embed_batch_size,
        settings.embedding_model,
    )
    with timed_stage("graph_build"), llm_stage("graph_extract"):
        PropertyGraphIndex(
            nodes=chunk_nodes(chunks, document_id, collection_id),
            kg_extractors=[extractor, NormalizeEntities(), recorder],
            property_graph_store=store,
            embed_model=embedder,
            embed_kg_nodes=False,  # entity names are embedded below; chunks keep their vectors
            show_progress=False,
        )
    link_mentions(settings, recorder.pairs)
    embed_entities(store, passage, [name for _, name in recorder.pairs], settings.embed_batch_size)
    graph_store.save_identity(store, document_id, identity)
    logger.info("graph_built", document_id=document_id, chunks=len(chunks))
    return "built"
