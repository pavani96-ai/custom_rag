"""Build and store one document's summary tree: load all chunks, reuse or build, then save."""

import psycopg
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.db.summary_trees import mark_building, mark_failed, save_tree, stored_identity
from app.observability import get_logger
from app.observability.tracing import timed_stage
from app.rag.providers.llm import build_llm
from app.rag.storage.vectorstore import load_all_chunks
from app.rag.summary_tree.build import build_tree, tree_identity, tree_model

logger = get_logger(__name__)


def build_document_tree(
    conn: psycopg.Connection,
    search: OpenSearch,
    settings: Settings,
    document_id: str,
    collection_id: str,
) -> str:
    """Build the document's tree unless a ready one has the same identity.

    Returns "built", "reused", or "no_chunks". A failed build is recorded, then re-raised.
    """
    chunks = load_all_chunks(search, document_id, settings)
    if not chunks:
        logger.warning("summary_tree_no_chunks", document_id=document_id)
        return "no_chunks"
    model = tree_model(settings)
    identity = tree_identity(chunks, model)
    if stored_identity(conn, document_id) == identity:
        logger.info("summary_tree_reused", document_id=document_id, chunks=len(chunks))
        return "reused"
    mark_building(conn, document_id, collection_id, identity)
    try:
        levels = _build_levels(settings, model, [text for _, text in chunks])
    except Exception as error:
        mark_failed(conn, document_id, type(error).__name__)
        raise
    save_tree(conn, document_id, levels, len(chunks))
    logger.info("summary_tree_built", document_id=document_id, chunks=len(chunks),
                levels=[len(level) for level in levels])
    return "built"


def _build_levels(settings: Settings, model: str, texts: list[str]) -> list:
    """Run the model calls that build the tree."""
    llm = build_llm(
        settings, model, thinking_level=settings.summary_thinking_level,
        timeout_ms=settings.summary_tree_timeout_ms,
    )
    with timed_stage("summary_tree"):
        return build_tree(llm, texts, settings)
