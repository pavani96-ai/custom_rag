"""Index one document: parse, chunk, embed, write to OpenSearch, then mark it ready or failed."""

from dataclasses import dataclass
from pathlib import PurePosixPath

import psycopg
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.db.jobs import record_failure, record_success, set_status
from app.observability import get_logger
from app.rag.providers.document_ai import ocr_pages
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import JinaLlamaEmbedding
from app.rag.services.pipeline import (
    Chunk,
    build_chunks,
    build_docling_chunks,
    extract_pages,
    is_docling_suffix,
)
from app.rag.storage.document_storage import ObjectStorage
from app.rag.storage.vectorstore import build_vector_store, count_chunks
from app.rag.structured.ingest import index_tables

logger = get_logger(__name__)


@dataclass(frozen=True)
class IndexJob:
    """Identifiers and source location for one document's indexing run."""

    job_id: str
    document_id: str
    collection_id: str
    workspace_id: str
    filename: str
    storage_key: str


def index_document(
    *,
    conn: psycopg.Connection,
    storage: ObjectStorage,
    embedder: Embedder,
    search: OpenSearch,
    job: IndexJob,
    settings: Settings,
) -> int:
    """Run the full indexing steps for one document and return its chunk count."""
    reused = _reuse_ready_index(conn, search, job.job_id, job.document_id, settings)
    if reused is not None:
        return reused

    set_status(conn, job.job_id, job.document_id, "running")
    return _run_steps(conn, storage, embedder, search, job, settings)


def _run_steps(
    conn: psycopg.Connection,
    storage: ObjectStorage,
    embedder: Embedder,
    search: OpenSearch,
    job: IndexJob,
    settings: Settings,
) -> int:
    """Load, chunk, embed, and write one document, then record success or failure."""
    try:
        data = storage.load(job.storage_key)
        pages, chunks = _load_chunks(data, job.storage_key, job.document_id, settings)
        if not chunks and _ocr_enabled(job.storage_key, settings):
            pages, chunks = _ocr_chunks(data, job.document_id, settings)
        if not chunks:
            _record_no_text(conn, job, pages)
            return 0
        _write_chunks(embedder, search, chunks, job, settings)
        index_tables(
            conn=conn,
            data=data,
            suffix=PurePosixPath(job.storage_key).suffix,
            collection_id=job.collection_id,
            document_id=job.document_id,
            settings=settings,
        )
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(conn, job.job_id, job.document_id)
        raise
    record_success(conn, job.job_id, job.document_id, pages)
    logger.info("index_succeeded", job_id=job.job_id, pages=pages, chunks=len(chunks))
    return len(chunks)


NO_TEXT_MESSAGE = (
    "No text could be read from this file. Handwritten or image-only pages need OCR "
    "that is not set up yet."
)


def _record_no_text(conn: psycopg.Connection, job: IndexJob, pages: int) -> None:
    """Mark a document failed when parsing finds no text, so it is never shown as ready."""
    logger.warning("index_no_text", job_id=job.job_id, document_id=job.document_id, pages=pages)
    record_failure(conn, job.job_id, job.document_id, NO_TEXT_MESSAGE)


def _reuse_ready_index(
    conn: psycopg.Connection,
    search: OpenSearch,
    job_id: str,
    document_id: str,
    settings: Settings,
) -> int | None:
    """Return the existing chunk count when a ready document is already indexed, else None."""
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
    if row != ("ready",):
        return None
    chunk_count = count_chunks(search, document_id, settings)
    if not chunk_count:
        return None
    set_status(conn, job_id, document_id, "succeeded")
    logger.info("index_reused", job_id=job_id, document_id=document_id, chunks=chunk_count)
    return chunk_count


def _load_chunks(
    data: bytes, storage_key: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Return the page count and chunks of the stored original's bytes.

    Layout-rich files go through Docling. Other types use the plain-text reader.
    """
    suffix = PurePosixPath(storage_key).suffix
    if is_docling_suffix(suffix):
        return build_docling_chunks(document_id, data, suffix, settings)
    pages = extract_pages(data, suffix)
    return len(pages), build_chunks(document_id, pages, settings)


def _ocr_enabled(storage_key: str, settings: Settings) -> bool:
    """Return True when a PDF should go to Document AI, which needs a configured processor."""
    return PurePosixPath(storage_key).suffix.lower() == ".pdf" and bool(
        settings.document_ai_processor_id
    )


def _ocr_chunks(data: bytes, document_id: str, settings: Settings) -> tuple[int, list[Chunk]]:
    """Read a PDF's pages with Document AI and chunk the text it returns."""
    logger.info("index_ocr_started", document_id=document_id)
    pages = ocr_pages(data, settings)
    return len(pages), build_chunks(document_id, pages, settings)


def _write_chunks(
    embedder: Embedder,
    search: OpenSearch,
    chunks: list[Chunk],
    job: IndexJob,
    settings: Settings,
) -> None:
    """Embed the chunks through LlamaIndex and write them to the chunk vector store."""
    if not chunks:
        return
    storage = StorageContext.from_defaults(
        vector_store=build_vector_store(search, embedder.dimension, settings)
    )
    nodes = [_chunk_node(chunk, job) for chunk in chunks]
    VectorStoreIndex(
        nodes,
        storage_context=storage,
        embed_model=JinaLlamaEmbedding(embedder, embedder, settings.embed_batch_size),
        show_progress=False,
    )


def _chunk_node(chunk: Chunk, job: IndexJob) -> TextNode:
    """Build one node with a stable ID. Its metadata is kept out of the embedded text."""
    metadata = {
        "chunk_id": chunk.chunk_id,
        "workspace_id": job.workspace_id,
        "collection_id": job.collection_id,
        "source_document_id": job.document_id,
        "filename": job.filename,
        "page": chunk.page,
        "headings": chunk.headings,
        "chunk_index": chunk.position,
    }
    keys = list(metadata)
    return TextNode(
        id_=chunk.chunk_id,
        text=chunk.text,
        metadata=metadata,
        excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )
