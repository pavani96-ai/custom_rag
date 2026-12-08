"""Index one document: parse, chunk, embed, write to OpenSearch, then mark it ready or failed.

Table files (CSV, XLSX, XLS, JSON) are stored as typed tables in PostgreSQL plus a few table-card
chunks for search, never their rows, never summaries or the graph (owner, 2026-12-07). Their
questions are answered by the table routes.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.db.database import Db
from app.db.jobs import record_failure, record_success, set_status
from app.guardrails.scan import InjectionScanner
from app.observability import get_logger
from app.observability.metrics import record_ingest_path
from app.observability.tracing import record_step, timed_stage
from app.rag.ingestion.titles import document_title, section_kind, title_text
from app.rag.providers.document_ai import OCR_MIME_TYPES, ocr_pages
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import JinaLlamaEmbedding
from app.rag.services.ingest_pipeline import (
    Chunk,
    build_chunks,
    build_docling_chunks,
    build_table_card_chunks,
    extract_pages,
    uses_docling,
)
from app.rag.storage.document_storage import ObjectStorage
from app.rag.storage.vectorstore import (
    build_vector_store,
    count_chunks,
    delete_chunk_ids,
    delete_document_chunks,
    load_all_chunks,
)
from app.rag.structured.table_ingest import index_tables, is_table_file
from app.rag.structured.table_query import table_cards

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
    *, db: Db, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Run the full indexing steps for one document and return its chunk count."""
    reused = _reuse_ready_index(db, search, job, settings)
    if reused is not None:
        return reused

    set_status(db, job.job_id, job.document_id, "running")
    if is_table_file(job.storage_key):
        return _run_table_steps(db, storage, embedder, search, job, settings)
    return _run_steps(db, storage, embedder, search, job, settings)


def _run_steps(
    db: Db, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Load, chunk, embed, and write one document, then record success or failure."""
    try:
        pages, chunks, reader = _readable_chunks(storage.load(job.storage_key), job, settings)
        if not chunks:
            record_ingest_path("no_text")
            _record_no_text(db, job, pages)
            return 0
        title = _title(db, job, chunks, settings)
        _replace_chunks(embedder, search, chunks, job, settings, title)
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(db, job.job_id, job.document_id)
        raise
    record_success(db, job.job_id, job.document_id, pages)
    record_ingest_path(reader)
    logger.info("index_succeeded", job_id=job.job_id, pages=pages, chunks=len(chunks))
    return len(chunks)


def _run_table_steps(
    db: Db, storage: ObjectStorage, embedder: Embedder, search: OpenSearch,
    job: IndexJob, settings: Settings,
) -> int:
    """Store a table file's sheets as typed tables and index a table card per sheet.

    Returns the chunk count. The cards (`table_cards`) describe columns, values and sample rows,
    never every row; they feed search only, never summaries or the graph. Cards from an
    earlier run are replaced only once the new ones are written; an unreadable file keeps them
    (its tables are not touched), and a file with no tables loses them.
    """
    try:
        data = storage.load(job.storage_key)
        tables = _index_tables(db, data, job, settings)
        if not tables:
            _clear_old_chunks(search, job, settings)
            record_failure(db, job.job_id, job.document_id, TABLE_EMPTY)
            return 0
        chunks = _table_card_chunks(db, job, settings)
        _replace_chunks(embedder, search, chunks, job, settings, job.filename)
    except ValueError as error:
        logger.warning("index_table_unreadable", job_id=job.job_id, error=str(error))
        record_failure(db, job.job_id, job.document_id, TABLE_UNREADABLE.format(error=error))
        return 0
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(db, job.job_id, job.document_id)
        raise
    record_success(db, job.job_id, job.document_id, len(tables))
    logger.info("index_tables_succeeded", job_id=job.job_id, tables=len(tables), chunks=len(chunks))
    return len(chunks)


def _table_card_chunks(db: Db, job: IndexJob, settings: Settings) -> list[Chunk]:
    """Write the stored sheets' table cards as search chunks."""
    with timed_stage("table_cards"):
        cards = table_cards(
            db, job.document_id, job.filename, settings.table_card_max_values,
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


def _record_no_text(db: Db, job: IndexJob, pages: int) -> None:
    """Mark a document failed when parsing finds no text, so it is never shown as ready."""
    logger.warning("index_no_text", job_id=job.job_id, document_id=job.document_id, pages=pages)
    record_failure(db, job.job_id, job.document_id, NO_TEXT_MESSAGE)


def _reuse_ready_index(
    db: Db, search: OpenSearch, job: IndexJob, settings: Settings
) -> int | None:
    """Return the existing chunk count when a ready document is already indexed, else None.

    A ready table file is reused only when both its typed tables and its chunks exist.
    """
    job_id, document_id = job.job_id, job.document_id
    status = db.query_value("SELECT status FROM documents WHERE id = %s", (document_id,))
    if status != "ready":
        return None
    if is_table_file(job.storage_key) and not _has_tables(db, document_id):
        return None
    chunk_count = count_chunks(search, document_id, settings)
    if not chunk_count:
        return None
    set_status(db, job_id, document_id, "succeeded")
    logger.info("index_reused", job_id=job_id, document_id=document_id, chunks=chunk_count)
    return chunk_count


def _has_tables(db: Db, document_id: str) -> bool:
    """Return True when the document has at least one stored dataset table."""
    found = db.query_value(
        "SELECT 1 FROM dataset_tables WHERE document_id = %s LIMIT 1", (document_id,)
    )
    return found is not None


def _load_chunks(
    data: bytes, storage_key: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk], str]:
    """Return the page count, chunks, and reader name of the stored original's bytes."""
    suffix = PurePosixPath(storage_key).suffix
    with timed_stage("parse_document"):
        record_step(input={"file_type": suffix, "bytes": len(data)})
        pages, chunks, reader = _parsed(data, suffix, document_id, settings)
        record_step(output={"pages": pages, "chunks": len(chunks), "reader": reader})
    return pages, chunks, reader


def _parsed(
    data: bytes, suffix: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk], str]:
    """Chunk with Docling when it reads the type; the plain reader only when Docling cannot.

    Docling failing, or reading no text from a file Document AI cannot OCR, counts as "cannot",
    and so does a .txt with no Markdown headings (Docling would find no structure in it).
    A PDF or image with no text is left empty here, so it goes to Document AI.
    """
    if not uses_docling(suffix, data):
        return (*_plain_chunks(data, suffix, document_id, settings), "plain")
    try:
        pages, chunks = build_docling_chunks(document_id, data, suffix, settings)
    except (RuntimeError, ValueError, OSError) as error:  # Docling's errors are RuntimeErrors
        logger.warning("docling_fallback", suffix=suffix, error_type=type(error).__name__)
        return _after_docling_error(data, suffix, document_id, settings)
    if chunks or suffix.lower() in OCR_MIME_TYPES:
        return pages, chunks, "docling"
    return (*_plain_chunks(data, suffix, document_id, settings), "plain")


def _after_docling_error(
    data: bytes, suffix: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk], str]:
    """Read a file Docling failed on: an image goes to Document AI, others to the plain reader."""
    if suffix.lower() in OCR_MIME_TYPES and suffix.lower() != ".pdf":
        return 0, [], "docling_fallback"
    return (*_plain_chunks(data, suffix, document_id, settings), "docling_fallback")


def _plain_chunks(
    data: bytes, suffix: str, document_id: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Read the file with SimpleDirectoryReader and split it with SentenceSplitter."""
    text_pages = extract_pages(data, suffix)
    return len(text_pages), build_chunks(document_id, text_pages, settings)


def _readable_chunks(
    data: bytes, job: IndexJob, settings: Settings
) -> tuple[int, list[Chunk], str]:
    """Return the page count, chunks, and reader name (docling, plain, or ocr) of a document.

    A PDF or image that the first reader finds no text in goes to Document AI when it is set up.
    """
    pages, chunks, reader = _load_chunks(data, job.storage_key, job.document_id, settings)
    if chunks or not _ocr_enabled(job.storage_key, settings):
        return pages, chunks, reader
    pages, chunks = _ocr_chunks(data, job.storage_key, job.document_id, settings)
    return pages, chunks, "ocr"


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
    """Remove every chunk of the document (a table file that now has no tables)."""
    with timed_stage("clear_old_chunks"):
        deleted = delete_document_chunks(search, job.document_id, settings)
        record_step(output={"deleted": deleted})


def _replace_chunks(
    embedder: Embedder, search: OpenSearch, chunks: list[Chunk], job: IndexJob,
    settings: Settings, title: str,
) -> None:
    """Write the new chunks, then delete the earlier run's chunks they replace.

    The old chunks stay searchable until the new ones are written (2026-12-08: clearing first
    left a reingested document unsearchable when embedding failed). Chunk IDs are stable, so an
    unchanged chunk is overwritten in place. If writing fails, the new chunks that were not
    there before are deleted, which leaves the earlier run's chunks as they were.
    """
    old = {chunk_id for chunk_id, _ in load_all_chunks(search, job.document_id, settings)}
    new = {chunk.chunk_id for chunk in chunks}
    try:
        _write_chunks(embedder, search, chunks, job, settings, title)
    except Exception:
        _undo_new_chunks(search, new - old, job, settings)
        raise
    with timed_stage("clear_old_chunks"):
        deleted = delete_chunk_ids(search, old - new, settings)
        record_step(output={"deleted": deleted})


def _undo_new_chunks(
    search: OpenSearch, chunk_ids: set[str], job: IndexJob, settings: Settings
) -> None:
    """Delete chunks a failed write may have added. A failure here is logged, not raised."""
    try:
        deleted = delete_chunk_ids(search, chunk_ids, settings)
    except Exception:
        logger.exception("index_undo_failed", job_id=job.job_id, document_id=job.document_id)
        return
    logger.warning("index_write_undone", job_id=job.job_id, deleted=deleted)


def _title(db: Db, job: IndexJob, chunks: list[Chunk], settings: Settings) -> str:
    """Return the document's title, read from its first chunks (stored, so read once)."""
    with timed_stage("title_extract"):
        texts = [title_text(chunk.text, chunk.headings) for chunk in chunks]
        return document_title(db, job.document_id, texts, settings)


def _write_chunks(
    embedder: Embedder, search: OpenSearch, chunks: list[Chunk], job: IndexJob, settings: Settings,
    title: str = "",
) -> None:
    """Embed the chunks through LlamaIndex and write them to the chunk vector store."""
    if not chunks:
        return
    storage = StorageContext.from_defaults(
        vector_store=build_vector_store(search, embedder.dimension, settings)
    )
    nodes = [_chunk_node(chunk, job, title) for chunk in chunks]
    with timed_stage("scan_chunks"):
        nodes = list(InjectionScanner(settings)(nodes))
    with timed_stage("embed_chunks"):
        record_step(input={"chunks": len(nodes)})
        VectorStoreIndex(
            nodes, storage_context=storage,
            embed_model=JinaLlamaEmbedding(
                embedder, embedder, settings.embed_batch_size, settings.jina_embedding_model
            ),
            show_progress=False,
        )


def _index_tables(
    db: Db, data: bytes, job: IndexJob, settings: Settings
) -> list[str]:
    """Store a table file's sheets as typed tables and return their names."""
    with timed_stage("index_tables"):
        tables = index_tables(
            db=db, data=data, suffix=PurePosixPath(job.storage_key).suffix,
            collection_id=job.collection_id, document_id=job.document_id, settings=settings,
        )
        record_step(output={"tables": len(tables or [])})
    return tables or []


def _chunk_node(chunk: Chunk, job: IndexJob, title: str = "") -> TextNode:
    """Build one node with a stable ID. Its metadata is kept out of the embedded text.

    document_title is an answer label; section_kind keeps reference lists out of the graph.
    """
    metadata = {
        "chunk_id": chunk.chunk_id, "workspace_id": job.workspace_id,
        "collection_id": job.collection_id, "source_document_id": job.document_id,
        "filename": job.filename, "page": chunk.page, "headings": chunk.headings,
        "chunk_index": chunk.position, "document_title": title,
        "section_kind": section_kind(chunk.headings),
    }
    keys = list(metadata)
    return TextNode(
        id_=chunk.chunk_id, text=chunk.text, metadata=metadata, excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )
