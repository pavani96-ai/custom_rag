"""Build a document's knowledge graph once, after indexing.

LlamaIndex's PropertyGraphIndex does the work: a small model reads each chunk and writes
(entity, relation, entity) paths (SimpleLLMPathExtractor), and the index stores the chunk and
its entities in Neo4j. Only the entity names are embedded (so a question can find entities by
meaning); chunk text is not, because the chunk vectors stay in OpenSearch.
Every chunk node carries collection_id and source_document_id; searches filter on them.

LlamaIndex writes a chunk-to-entity MENTIONS link only when it first inserts an entity, so a
second chunk that names the same entity would get no link. MentionRecorder remembers every
(chunk, entity) pair during extraction and link_mentions writes the missing links.
"""

import hashlib
import re
from typing import Any

from llama_index.core import PropertyGraphIndex
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
from llama_index.core.schema import BaseNode, TextNode, TransformComponent
from opensearchpy import OpenSearch
from pydantic import PrivateAttr

from app.config.settings import Settings
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.graph.communities import build_communities
from app.rag.graph.store import (
    ENTITY_LABEL,
    NODE_LABEL,
    delete_document_graph,
    get_graph_store,
    save_identity,
    stored_identity,
)
from app.rag.providers.embedder import JinaEmbedder
from app.rag.providers.llm import JinaLlamaEmbedding, build_llm
from app.rag.storage.vectorstore import load_all_chunks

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
    """

    def __call__(self, nodes: list[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Normalize the entity and relation names the extractor put in each node's metadata."""
        for node in nodes:
            for entity in node.metadata.get(KG_NODES_KEY, []):
                entity.name = normalize_name(entity.name)
            for relation in node.metadata.get(KG_RELATIONS_KEY, []):
                relation.source_id = normalize_name(relation.source_id)
                relation.target_id = normalize_name(relation.target_id)
        return nodes


def graph_identity(chunks: list[tuple[str, str]], model: str, max_paths: int) -> str:
    """Hash the ordered chunk IDs and texts, the model, and the settings that shape the graph."""
    digest = hashlib.sha256(f"{model}\n{GRAPH_VERSION}\n{max_paths}\n".encode())
    for chunk_id, text in chunks:
        digest.update(f"{chunk_id}\n{hashlib.sha256(text.encode()).hexdigest()}\n".encode())
    return digest.hexdigest()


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
            id_=chunk_id,
            text=text,
            metadata=dict(metadata),
            excluded_embed_metadata_keys=list(metadata),
            excluded_llm_metadata_keys=list(metadata),
        )
        for chunk_id, text in chunks
    ]


def link_mentions(settings: Settings, pairs: list[tuple[str, str]]) -> None:
    """Write a MENTIONS link from each chunk to each entity it names (idempotent)."""
    store = get_graph_store(settings)
    rows = [{"chunk": chunk_id, "entity": entity_id} for chunk_id, entity_id in pairs]
    for start in range(0, len(rows), LINK_BATCH):
        store.structured_query(
            f"""
            UNWIND $rows AS row
            MATCH (c:`{NODE_LABEL}` {{id: row.chunk}})
            MATCH (e:`{ENTITY_LABEL}` {{id: row.entity}})
            MERGE (c)-[:MENTIONS]->(e)
            """,
            param_map={"rows": rows[start : start + LINK_BATCH]},
        )


def embed_entities(store: Any, embedder: JinaEmbedder, names: list[str], batch: int) -> None:
    """Embed the entity names (short strings) and store each vector on its Neo4j entity node."""
    unique = sorted(set(names))
    for start in range(0, len(unique), batch):
        part = unique[start : start + batch]
        rows = [{"id": n, "embedding": v} for n, v in zip(part, embedder.embed(part), strict=True)]
        store.structured_query(
            f"""
            UNWIND $rows AS row
            MATCH (e:{ENTITY_LABEL} {{id: row.id}})
            CALL db.create.setNodeVectorProperty(e, 'embedding', row.embedding)
            RETURN count(*)
            """,
            param_map={"rows": rows},
        )


def build_document_graph(
    search: OpenSearch, settings: Settings, document_id: str, collection_id: str
) -> str:
    """Build the document's graph from its chunks, unless the stored one matches them.

    Returns "built", "unchanged" (same chunks, model and settings: no model calls), or "no_chunks".
    """
    chunks = load_all_chunks(search, document_id, settings)
    if not chunks:
        return "no_chunks"
    store = get_graph_store(settings)
    identity = graph_identity(chunks, graph_model(settings), settings.graph_max_paths_per_chunk)
    if stored_identity(store, document_id) == identity:
        build_communities(settings, document_id, collection_id, chunks)
        return "unchanged"
    delete_document_graph(store, document_id)
    recorder = MentionRecorder()
    extractor = SimpleLLMPathExtractor(
        llm=build_llm(settings, model=graph_model(settings)),
        max_paths_per_chunk=settings.graph_max_paths_per_chunk,
    )
    passage = JinaEmbedder(settings, "retrieval.passage")
    embedder = JinaLlamaEmbedding(
        passage, JinaEmbedder(settings, "retrieval.query"), settings.embed_batch_size
    )
    with timed_stage("graph_build"), llm_stage("graph_extract"):
        PropertyGraphIndex(
            nodes=chunk_nodes(chunks, document_id, collection_id),
            kg_extractors=[extractor, NormalizeEntities(), recorder],
            property_graph_store=store,
            embed_model=embedder,
            embed_kg_nodes=False,  # entity names are embedded below, chunks stay in OpenSearch
            show_progress=False,
        )
    link_mentions(settings, recorder.pairs)
    embed_entities(store, passage, [name for _, name in recorder.pairs], settings.embed_batch_size)
    build_communities(settings, document_id, collection_id, chunks)
    save_identity(store, document_id, identity)
    logger.info("graph_built", document_id=document_id, chunks=len(chunks))
    return "built"
