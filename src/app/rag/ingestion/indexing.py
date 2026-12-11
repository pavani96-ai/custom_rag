"""Index one document: parse, chunk, embed, write to Neo4j, then mark it ready or failed.

Table files (CSV, XLSX, XLS, JSON) are stored as typed tables in PostgreSQL plus a few table-card
chunks for search, never their rows, never summaries or the graph (owner, 2026-12-07). Their
questions are answered by the table routes.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath

from llama_index.core.schema import TextNode

from app.config.settings import Settings
from app.db.database import Db
from app.db.jobs import record_failure, record_success, set_status
from app.guardrails.scan import InjectionScanner
from app.observability.logs import get_logger
from app.observability.metrics import record_ingest_path
from app.observability.tracing import record_step, timed_stage
from app.rag.ingestion.titles import document_title, embedded_title, section_kind, title_text
from app.rag.providers.document_ai import OCR_MIME_TYPES, ocr_pages
from app.rag.providers.embedder import Embedder
from app.rag.services import ingest_pipeline
from app.rag.storage.chunk_store import ChunkStore, chunk_row
from app.rag.storage.document_storage import ObjectStorage
from app.rag.structured.table_cards import table_cards
from app.rag.structured.table_ingest import index_tables, is_table_file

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
    *, db: Db, storage: ObjectStorage, embedder: Embedder, store: ChunkStore,
    job: IndexJob, settings: Settings,
) -> int:
    """Run the full indexing steps for one document and return its chunk count."""
    reused = _reuse_ready_index(db, store, job, settings)
    if reused is not None:
        return reused

    set_status(db, job.job_id, job.document_id, "running")
    if is_table_file(job.storage_key):
        return _run_table_steps(db, storage, embedder, store, job, settings)
    return _run_steps(db, storage, embedder, store, job, settings)


def _run_steps(
    db: Db, storage: ObjectStorage, embedder: Embedder, store: ChunkStore,
    job: IndexJob, settings: Settings,
) -> int:
    """Load, chunk, embed, and write one document, then record success or failure."""
    try:
        data = storage.load(job.storage_key)
        pages, chunks, reader = _readable_chunks(data, job, settings)
        if not chunks:
            record_ingest_path("no_text")
            _record_no_text(db, job, pages)
            return 0
        if reader != "ocr" and _is_scanned(job.storage_key, pages, chunks, settings):
            _record_scanned(db, job, pages, chunks)
            return 0
        title = _title(db, job, chunks, data, settings)
        _replace_chunks(embedder, store, chunks, job, settings, title)
    except Exception:
        logger.exception("index_failed", job_id=job.job_id, document_id=job.document_id)
        record_failure(db, job.job_id, job.document_id)
        raise
    record_success(db, job.job_id, job.document_id, pages)
    record_ingest_path(reader)
    logger.info("index_succeeded", job_id=job.job_id, pages=pages, chunks=len(chunks))
    return len(chunks)


def _run_table_steps(
    db: Db, storage: ObjectStorage, embedder: Embedder, store: ChunkStore,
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
            _clear_old_chunks(store, job, settings)
            record_failure(db, job.job_id, job.document_id, TABLE_EMPTY)
            return 0
        chunks = _table_card_chunks(db, job, settings)
        _replace_chunks(embedder, store, chunks, job, settings, job.filename)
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


def _table_card_chunks(db: Db, job: IndexJob, settings: Settings) -> list[ingest_pipeline.Chunk]:
    """Write the stored sheets' table cards as search chunks."""
    with timed_stage("table_cards"):
        cards = table_cards(
            db, job.document_id, job.filename, settings.table_card_max_values,
            settings.chunk_chars,
        )
        chunks = ingest_pipeline.build_table_card_chunks(job.document_id, cards)
        record_step(output={"sheets": len(cards), "chunks": len(chunks)})
    return chunks


TABLE_UNREADABLE = "This table file could not be read: {error}"
TABLE_EMPTY = "This table file has no rows to store."
NO_TEXT_MESSAGE = (
    "No text could be read from this file. Handwritten or image-only pages need OCR "
    "that is not set up yet."
)
SCANNED_MESSAGE = (
    "This file has scanned pages ({empty} of {pages} have no readable text). Scanned documents "
    "are not supported yet; upload a version with selectable text."
)


def _empty_pages(pages: int, chunks: list[ingest_pipeline.Chunk]) -> int:
    """Return how many of the document's pages have no chunk, so no readable text."""
    return max(0, pages - len({chunk.page for chunk in chunks}))


def _is_scanned(
    storage_key: str, pages: int, chunks: list[ingest_pipeline.Chunk], settings: Settings
) -> bool:
    """Return True when a PDF read by a text reader has too many pages with no text."""
    if _suffix(storage_key) != ".pdf" or pages < 1:
        return False
    return _empty_pages(pages, chunks) / pages > settings.scanned_pages_max_share


def _record_scanned(
    db: Db, job: IndexJob, pages: int, chunks: list[ingest_pipeline.Chunk]
) -> None:
    """Mark a PDF with scanned pages failed, so no answer covers only part of it."""
    empty = _empty_pages(pages, chunks)
    logger.warning("index_scanned", job_id=job.job_id, document_id=job.document_id, pages=pages)
    message = SCANNED_MESSAGE.format(empty=empty, pages=pages)
    record_failure(db, job.job_id, job.document_id, message)


def _record_no_text(db: Db, job: IndexJob, pages: int) -> None:
    """Mark a document failed when parsing finds no text, so it is never shown as ready."""
    logger.warning("index_no_text", job_id=job.job_id, document_id=job.document_id, pages=pages)
    record_failure(db, job.job_id, job.document_id, NO_TEXT_MESSAGE)


def _reuse_ready_index(
    db: Db, store: ChunkStore, job: IndexJob, settings: Settings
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
    chunk_count = store.count(document_id)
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
) -> tuple[int, list[ingest_pipeline.Chunk], str]:
    """Return the page count, chunks, and reader name of the stored original's bytes."""
    suffix = PurePosixPath(storage_key).suffix
    with timed_stage("parse_document"):
        record_step(input={"file_type": suffix, "bytes": len(data)})
        pages, chunks, reader = _parsed(data, suffix, document_id, settings)
        record_step(output={"pages": pages, "chunks": len(chunks), "reader": reader})
    return pages, chunks, reader


def _parsed(
    data: bytes, suffix: str, document_id: str, settings: Settings
) -> tuple[int, list[ingest_pipeline.Chunk], str]:
    """Chunk with the layout ingestor when it reads the type; the plain reader for the rest.

    The ingestor failing counts as "cannot" and falls back to the plain reader. An image has no
    text layer, and a PDF it reads no text from is a scan: both are left empty here, so they go
    to Document AI.
    """
    kind = suffix.lower()
    if kind in OCR_MIME_TYPES and kind != ".pdf":
        return 0, [], "plain"
    if not ingest_pipeline.uses_layout_reader(suffix):
        return (*_plain_chunks(data, suffix, document_id, settings), "plain")
    try:
        pages, chunks = ingest_pipeline.build_layout_chunks(document_id, data, suffix, settings)
    except (RuntimeError, ValueError, OSError) as error:  # LayoutIngestorError is a RuntimeError
        logger.warning("layout_fallback", suffix=suffix, error_type=type(error).__name__)
        return (*_plain_chunks(data, suffix, document_id, settings), "layout_fallback")
    if chunks or kind in OCR_MIME_TYPES:
        return pages, chunks, "layout"
    return (*_plain_chunks(data, suffix, document_id, settings), "plain")


def _plain_chunks(
    data: bytes, suffix: str, document_id: str, settings: Settings
) -> tuple[int, list[ingest_pipeline.Chunk]]:
    """Read the file with SimpleDirectoryReader and split it with SentenceSplitter."""
    text_pages = ingest_pipeline.extract_pages(data, suffix)
    return len(text_pages), ingest_pipeline.build_chunks(document_id, text_pages, settings)


def _readable_chunks(
    data: bytes, job: IndexJob, settings: Settings
) -> tuple[int, list[ingest_pipeline.Chunk], str]:
    """Return the page count, chunks, and reader name (layout, plain, or ocr) of a document.

    A PDF or image that the first reader finds no text in goes to Document AI when it is set up.
    """
    pages, chunks, reader = _load_chunks(data, job.storage_key, job.document_id, settings)
    if chunks or not _ocr_enabled(job.storage_key, settings):
        return pages, chunks, reader
    pages, chunks = _ocr_chunks(data, job.storage_key, job.document_id, settings)
    return pages, chunks, "ocr"


def _ocr_enabled(storage_key: str, settings: Settings) -> bool:
    """Return True when a PDF or image can go to Document AI: OCR_ENABLED and a processor ID."""
    configured = settings.ocr_enabled and bool(settings.document_ai_processor_id)
    return configured and _suffix(storage_key) in OCR_MIME_TYPES


def _suffix(storage_key: str) -> str:
    """Return the lower-case file suffix of a storage key."""
    return PurePosixPath(storage_key).suffix.lower()


def _ocr_chunks(
    data: bytes, storage_key: str, document_id: str, settings: Settings
) -> tuple[int, list[ingest_pipeline.Chunk]]:
    """Read a scanned PDF's or an image's pages with Document AI and chunk the text."""
    logger.info("index_ocr_started", document_id=document_id)
    with timed_stage("ocr_document"):
        pages = ocr_pages(data, settings, OCR_MIME_TYPES[_suffix(storage_key)])
        chunks = ingest_pipeline.build_chunks(document_id, pages, settings)
        record_step(output={"pages": len(pages), "chunks": len(chunks)})
    return len(pages), chunks


def _clear_old_chunks(store: ChunkStore, job: IndexJob, settings: Settings) -> None:
    """Remove every chunk of the document (a table file that now has no tables)."""
    with timed_stage("clear_old_chunks"):
        deleted = store.delete_document(job.document_id)
        record_step(output={"deleted": deleted})


def _replace_chunks(
    embedder: Embedder, store: ChunkStore, chunks: list[ingest_pipeline.Chunk], job: IndexJob,
    settings: Settings, title: str,
) -> None:
    """Write the new chunks, then delete the earlier run's chunks they replace.

    The old chunks stay searchable until the new ones are written (2026-12-08: clearing first
    left a reingested document unsearchable when embedding failed). Chunk IDs are stable, so an
    unchanged chunk is overwritten in place. If writing fails, the new chunks that were not
    there before are deleted, which leaves the earlier run's chunks as they were.
    """
    old = {chunk_id for chunk_id, _ in store.all_chunks(job.document_id)}
    new = {chunk.chunk_id for chunk in chunks}
    try:
        _write_chunks(embedder, store, chunks, job, settings, title)
    except Exception:
        _undo_new_chunks(store, new - old, job)
        raise
    with timed_stage("clear_old_chunks"):
        deleted = store.delete_ids(old - new)
        record_step(output={"deleted": deleted})


def _undo_new_chunks(store: ChunkStore, chunk_ids: set[str], job: IndexJob) -> None:
    """Delete chunks a failed write may have added. A failure here is logged, not raised."""
    try:
        deleted = store.delete_ids(chunk_ids)
    except Exception:
        logger.exception("index_undo_failed", job_id=job.job_id, document_id=job.document_id)
        return
    logger.warning("index_write_undone", job_id=job.job_id, deleted=deleted)


def _title(
    db: Db, job: IndexJob, chunks: list[ingest_pipeline.Chunk], data: bytes, settings: Settings
) -> str:
    """Return the document's title: the file's own metadata title, else read from its chunks."""
    with timed_stage("title_extract"):
        texts = [title_text(chunk.text, chunk.headings) for chunk in chunks]
        embedded = embedded_title(data, PurePosixPath(job.storage_key).suffix)
        return document_title(db, job.document_id, texts, settings, embedded)


def _write_chunks(
    embedder: Embedder, store: ChunkStore, chunks: list[ingest_pipeline.Chunk], job: IndexJob,
    settings: Settings,
    title: str = "",
) -> None:
    """Scan the chunks, embed them in batches, and write them to the chunk store."""
    if not chunks:
        return
    nodes = [_chunk_node(chunk, job, title) for chunk in chunks]
    with timed_stage("scan_chunks"):
        nodes = list(InjectionScanner(settings)(nodes))
    with timed_stage("embed_chunks"):
        record_step(input={"chunks": len(nodes)})
        embeddings = _embed_texts(embedder, [node.get_content() for node in nodes], settings)
    rows = [
        chunk_row(node.node_id, node.get_content(), embedding, node.metadata)
        for node, embedding in zip(nodes, embeddings, strict=True)
    ]
    with timed_stage("write_chunks"):
        prop = getattr(embedder, "vector_property", "embedding")
        if prop == "embedding":
            store.write_chunks(rows)
        else:
            store.write_chunks(rows, prop)


def _embed_texts(embedder: Embedder, texts: list[str], settings: Settings) -> list[list[float]]:
    """Embed the texts, EMBED_BATCH_SIZE per provider call, and return the vectors in order."""
    step = settings.embed_batch_size
    vectors: list[list[float]] = []
    for start in range(0, len(texts), step):
        vectors.extend(embedder.embed(texts[start:start + step]))
    return vectors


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


def _chunk_node(chunk: ingest_pipeline.Chunk, job: IndexJob, title: str = "") -> TextNode:
    """Build one node with a stable ID. Its metadata is stored on the chunk, never embedded.

    document_title is an answer label; section_kind keeps reference lists out of the graph.
    """
    metadata = {
        "chunk_id": chunk.chunk_id, "workspace_id": job.workspace_id,
        "collection_id": job.collection_id, "source_document_id": job.document_id,
        "filename": job.filename, "page": chunk.page, "headings": chunk.headings,
        "chunk_index": chunk.position, "document_title": title,
        "section_kind": section_kind(chunk.headings),
    }
    return TextNode(id_=chunk.chunk_id, text=chunk.text, metadata=metadata)
