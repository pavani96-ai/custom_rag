"""Upload pipeline: validate and store uploaded PDFs, then queue each stored original for indexing.

Routes call these functions after they check the collection. A missing original raises
HTTPException 409 here; a later step can turn that into a domain error that routes map.
"""

from uuid import UUID

from fastapi import HTTPException, UploadFile
from psycopg import errors

from app.config.settings import Settings
from app.db.database import AsyncDb
from app.db.jobs import RetryCandidate, find_retry_candidate
from app.exception_handling.exceptions import OriginalNotStoredError
from app.rag.providers.web_fetch import LinkError, fetch_link
from app.rag.storage import document_storage
from app.rag.storage.chunk_store import get_async_chunk_store
from app.schema.models import IngestItem, IngestOut, UploadResult
from app.workers.ingest import QueueResult, queue_document, requeue_document


async def process_upload(
    storage: document_storage.ObjectStorage, collection_id: UUID, upload: UploadFile,
    settings: Settings
) -> UploadResult:
    """Read one upload, reject it if invalid, otherwise store it."""
    filename = upload.filename or ""
    data = await upload.read(settings.max_upload_bytes + 1)
    problem = document_storage.validate_upload(filename, data, settings)
    if problem:
        return UploadResult(filename=filename, status="failed", error=problem)
    return await document_storage.store_original(storage, collection_id, filename, data)


async def process_link(
    storage: document_storage.ObjectStorage, collection_id: UUID, link: str, settings: Settings
) -> UploadResult:
    """Download a web link, reject it if invalid, otherwise store it like an upload."""
    try:
        filename, data = await fetch_link(link, settings)
    except LinkError as error:
        return UploadResult(filename="link", status="failed", error=str(error))
    problem = document_storage.validate_upload(filename, data, settings)
    if problem:
        return UploadResult(filename=filename, status="failed", error=problem)
    return await document_storage.store_original(storage, collection_id, filename, data)


def check_batch_size(files: list[UploadFile], settings: Settings) -> None:
    """Reject the whole upload request with 413 when its files together exceed the batch limit."""
    total = sum(upload.size or 0 for upload in files)
    if total > settings.max_batch_bytes:
        limit_mb = settings.max_batch_bytes // (1024 * 1024)
        detail = f"Upload batch is over {limit_mb} MB in total. Send fewer or smaller files."
        raise HTTPException(status_code=413, detail=detail)


def accepted_response(document_id: str, job_id: str, filename: str, status: str) -> IngestOut:
    """Build the response that tells the browser which job tracks the document."""
    return IngestOut(
        document_id=UUID(document_id), job_id=UUID(job_id), filename=filename, status=status,
    )


async def queue_one(
    db: AsyncDb, storage: document_storage.ObjectStorage, collection_id: UUID, workspace_id: str,
    item: IngestItem,
) -> IngestOut:
    """Queue indexing for one stored original and return its job IDs. 409 if not stored."""
    try:
        result = await queue_document(db, storage, collection_id, workspace_id, item)
    except OriginalNotStoredError as exc:
        detail = f"Original not stored: {item.filename}"
        raise HTTPException(status_code=409, detail=detail) from exc
    return accepted_response(result.document_id, result.job_id, result.filename, result.status)


async def retry_one(
    db: AsyncDb, settings: Settings, collection_id: UUID, document_id: UUID,
    reingest: bool = False,
) -> IngestOut:
    """Queue a document for indexing again. 404 if unknown, 409 if it cannot be queued.

    A retry accepts a failed document, or a ready one with no searchable chunks. A reingest
    (reingest=True) also accepts any ready document, to index it again with the current
    chunking, scan, and models. A document that is queued or running is always refused.
    """
    candidate = await find_retry_candidate(db, collection_id, document_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    reingestable = reingest and candidate.status == "ready"
    if not reingestable and not await _is_retryable(candidate, settings):
        detail = "Only failed or empty documents can be retried."
        raise HTTPException(status_code=409, detail=detail)
    result = await _requeue_or_conflict(db, collection_id, candidate)
    return accepted_response(result.document_id, result.job_id, result.filename, result.status)


async def _requeue_or_conflict(
    db: AsyncDb, collection_id: UUID, candidate: RetryCandidate
) -> QueueResult:
    """Queue the document, mapping a duplicate or concurrent retry to 409."""
    try:
        result = await requeue_document(db, collection_id, candidate)
    except errors.UniqueViolation as exc:
        detail = "This file is already indexed in this collection."
        raise HTTPException(status_code=409, detail=detail) from exc
    if result is None:
        raise HTTPException(status_code=409, detail="This document is already being processed.")
    return result


async def _is_retryable(candidate: RetryCandidate, settings: Settings) -> bool:
    """Return True for a failed document, or a ready one with no searchable chunks."""
    if candidate.status == "failed":
        return True
    return candidate.status == "ready" and await _chunk_count(candidate.document_id, settings) == 0


async def _chunk_count(document_id: str, settings: Settings) -> int:
    """Count a document's chunks in the chunk store."""
    return await get_async_chunk_store(settings).count(document_id)
