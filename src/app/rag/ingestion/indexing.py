"""Index one document: parse, chunk, embed, write to OpenSearch, then mark it ready or failed.

Table files (CSV, XLSX, XLS, JSON) are stored as typed tables in PostgreSQL plus a few table-card
chunks for search, never their rows, never summaries or the graph (owner, 2026-12-07). Their
questions are answered by the table routes.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath

import psycopg
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.db.jobs import record_failure, record_success, set_status
from app.guardrails.scan import InjectionScanner
from app.observability import get_logger
from app.observability.langfuse_tracing import record_step
from app.observability.tracing import timed_stage
from app.rag.providers.document_ai import OCR_MIME_TYPES, ocr_pages
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import JinaLlamaEmbedding
from app.rag.services.pipeline import (
    Chunk,
    build_chunks,
    build_docling_chunks,
    build_table_card_chunks,
    extract_pages,
    is_docling_suffix,
)
from app.rag.storage.document_storage import ObjectStorage
from app.rag.storage.vectorstore import build_vector_store, count_chunks, delete_document_chunks
from app.rag.structured.ingest import index_tables
from app.rag.structured.parse import is_table_file
from app.rag.structured.table_schema import table_cards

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
    *, conn: psycopg.Connection, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Run the full indexing steps for one document and return its chunk count."""
    reused = _reuse_ready_index(conn, search, job, settings)
    if reused is not None:
        return reused

    set_status(conn, job.job_id, job.document_id, "running")
    if is_table_file(job.storage_key):
        return _run_table_steps(conn, storage, embedder, search, job, settings)
    return _run_steps(conn, storage, embedder, search, job, settings)


def _run_steps(
    conn: psycopg.Connection, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Load, chunk, embed, and write one document, then record success or failure."""
    try:
        data = storage.load(job.storage_key)
        pages, chunks = _load_chunks(data, job.storage_key, job.document_id, settings)
        if not chunks and _ocr_enabled(job.storage_key, settings):
            pages, chunks = _ocr_chunks(data, job.storage_key, job.document_id, settings)
        if not chunks:
            _record_no_text(conn, job, pages)
            return 0
        _clear_old_chunks(search, job, settings)
        _write_chunks(embedder, search, chunks, job, settings)
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(conn, job.job_id, job.document_id)
        raise
    record_success(conn, job.job_id, job.document_id, pages)
    logger.info("index_succeeded", job_id=job.job_id, pages=pages, chunks=len(chunks))
    return len(chunks)


def _run_table_steps(
    conn: psycopg.Connection, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Store a table file's sheets as typed tables and index a table card per sheet.

    Returns the chunk count. The cards (`table_cards`) describe columns, values and sample rows,
    never every row; they feed search only, never summaries or the graph. Chunks from an
    earlier run are removed first, so a reingest leaves no stale ones.
    """
    try:
        data = storage.load(job.storage_key)
        _clear_old_chunks(search, job, settings)
        tables = _index_tables(conn, data, job, settings)
        if not tables:
            record_failure(conn, job.job_id, job.document_id, TABLE_EMPTY)
            return 0
        chunks = _table_card_chunks(conn, job, settings)
        _write_chunks(embedder, search, chunks, job, settings)
    except ValueError as error:
        logger.warning("index_table_unreadable", job_id=job.job_id, error=str(error))
        record_failure(conn, job.job_id, job.document_id, TABLE_UNREADABLE.format(error=error))
        return 0
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(conn, job.job_id, job.document_id)
        raise
    record_success(conn, job.job_id, job.document_id, len(tables))
    logger.info("index_tables_succeeded", job_id=job.job_id, tables=len(tables), chunks=len(chunks))
    return len(chunks)


def _table_card_chunks(conn: psycopg.Connection, job: IndexJob, settings: Settings) -> list[Chunk]:
    """Write the stored sheets' table cards as search chunks."""
    with timed_stage("table_cards"):
        cards = table_cards(
            conn, job.document_id, job.filename, settings.table_card_max_values,
            settings.chunk_chars,
        )
        chunks = build_table_card_chunks(job.document_id, cards)
        record_step(output={"sheets": len(cards), "chunks": len(chunks)})
    return chunks


TABLE_UNREADABLE = "This table file could not be read: {error}"
TABLE_EMPTY = "This table file has no rows to store."
NO_TEXT_MESSAGE = (
    "No text could be read from this file. Handwritten or image-only pages need OCR "
    "that is not set up yet."
)


def _record_no_text(conn: psycopg.Connection, job: IndexJob, pages: int) -> None:
    """Mark a document failed when parsing finds no text, so it is never shown as ready."""
    logger.warning("index_no_text", job_id=job.job_id, document_id=job.document_id, pages=pages)
    record_failure(conn, job.job_id, job.document_id, NO_TEXT_MESSAGE)


def _reuse_ready_index(
    conn: psycopg.Connection, search: OpenSearch, job: IndexJob, settings: Settings
) -> int | None:
    """Return the existing chunk count when a ready document is already indexed, else None.

    A ready table file is reused only when both its typed tables and its chunks exist.
    """
    job_id, document_id = job.job_id, job.document_id
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
    if row != ("ready",):
        return None
    if is_table_file(job.storage_key) and not _has_tables(conn, document_id):
        return None
    chunk_count = count_chunks(search, document_id, settings)
    if not chunk_count:
        return None
    set_status(conn, job_id, document_id, "succeeded")
    logger.info("index_reused", job_id=job_id, document_id=document_id, chunks=chunk_count)
    return chunk_count


def _has_tables(conn: psycopg.Connection, document_id: str) -> bool:
    """Return True when the document has at least one stored dataset table."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM dataset_tables WHERE document_id = %s LIMIT 1", (document_id,))
        return cur.fetchone() is not None


def _load_chunks(
    data: bytes, storage_key: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Return the page count and chunks of the stored original's bytes.

    Layout-rich files go through Docling. Other types use the plain-text reader.
    """
    suffix = PurePosixPath(storage_key).suffix
    with timed_stage("parse_document"):
        record_step(input={"file_type": suffix, "bytes": len(data)})
        if is_docling_suffix(suffix):
            pages, chunks = build_docling_chunks(document_id, data, suffix, settings)
        else:
            text_pages = extract_pages(data, suffix)
            pages, chunks = len(text_pages), build_chunks(document_id, text_pages, settings)
        record_step(output={"pages": pages, "chunks": len(chunks)})
    return pages, chunks


def _ocr_enabled(storage_key: str, settings: Settings) -> bool:
    """Return True when a PDF or image can go to Document AI, which needs a configured processor."""
    return _suffix(storage_key) in OCR_MIME_TYPES and bool(settings.document_ai_processor_id)


def _suffix(storage_key: str) -> str:
    """Return the lower-case file suffix of a storage key."""
    return PurePosixPath(storage_key).suffix.lower()


def _ocr_chunks(
    data: bytes, storage_key: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Read a scanned PDF's or an image's pages with Document AI and chunk the text."""
    logger.info("index_ocr_started", document_id=document_id)
    with timed_stage("ocr_document"):
        pages = ocr_pages(data, settings, OCR_MIME_TYPES[_suffix(storage_key)])
        chunks = build_chunks(document_id, pages, settings)
        record_step(output={"pages": len(pages), "chunks": len(chunks)})
    return len(pages), chunks


def _clear_old_chunks(search: OpenSearch, job: IndexJob, settings: Settings) -> None:
    """Remove the document's chunks from an earlier run, so a reingest leaves no stale ones."""
    with timed_stage("clear_old_chunks"):
        deleted = delete_document_chunks(search, job.document_id, settings)
        record_step(output={"deleted": deleted})


def _write_chunks(
    embedder: Embedder, search: OpenSearch, chunks: list[Chunk], job: IndexJob, settings: Settings,
) -> None:
    """Embed the chunks through LlamaIndex and write them to the chunk vector store."""
    if not chunks:
        return
    storage = StorageContext.from_defaults(
        vector_store=build_vector_store(search, embedder.dimension, settings)
    )
    nodes = [_chunk_node(chunk, job) for chunk in chunks]
    with timed_stage("scan_chunks"):
        nodes = list(InjectionScanner(settings)(nodes))
    with timed_stage("embed_chunks"):
        record_step(input={"chunks": len(nodes)})
        VectorStoreIndex(
            nodes, storage_context=storage,
            embed_model=JinaLlamaEmbedding(embedder, embedder, settings.embed_batch_size),
            show_progress=False,
        )


def _index_tables(
    conn: psycopg.Connection, data: bytes, job: IndexJob, settings: Settings
) -> list[str]:
    """Store a table file's sheets as typed tables and return their names."""
    with timed_stage("index_tables"):
        tables = index_tables(
            conn=conn, data=data, suffix=PurePosixPath(job.storage_key).suffix,
            collection_id=job.collection_id, document_id=job.document_id, settings=settings,
        )
        record_step(output={"tables": len(tables or [])})
    return tables or []


def _chunk_node(chunk: Chunk, job: IndexJob) -> TextNode:
    """Build one node with a stable ID. Its metadata is kept out of the embedded text."""
    metadata = {
        "chunk_id": chunk.chunk_id, "workspace_id": job.workspace_id,
        "collection_id": job.collection_id, "source_document_id": job.document_id,
        "filename": job.filename, "page": chunk.page, "headings": chunk.headings,
        "chunk_index": chunk.position,
    }
    keys = list(metadata)
    return TextNode(
        id_=chunk.chunk_id, text=chunk.text, metadata=metadata, excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )
