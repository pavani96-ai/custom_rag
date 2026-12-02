"""Queue side of ingestion: record a stored original as a job and hand it to the Celery worker."""

from dataclasses import dataclass
from uuid import UUID

import psycopg
from psycopg import errors

from app.db.jobs import (
    ExistingDocument,
    RetryCandidate,
    find_active_document,
    insert_queued,
    mark_published,
    reset_for_retry,
)
from app.rag.storage.document_storage import ObjectStorage, require_original
from app.schema.models import IngestItem
from app.workers.tasks import index_document_task


@dataclass(frozen=True)
class QueueResult:
    """The document and job that represent a stored original, and whether it was new."""

    document_id: str
    job_id: str
    filename: str
    status: str


def queue_document(
    conn: psycopg.Connection,
    storage: ObjectStorage,
    collection_id: UUID,
    workspace_id: str,
    item: IngestItem,
) -> QueueResult:
    """Queue a stored original for indexing, or reuse the unfailed document with the same bytes.

    Duplicates are found by SHA-256 within the collection. A concurrent identical upload that
    loses the insert race (unique index violation) also gets the winner's document.
    """
    storage_key = require_original(storage, collection_id, item.upload_id, item.filename)
    existing = find_active_document(conn, collection_id, item.upload_id)
    if existing is not None:
        return _duplicate(existing)
    try:
        document_id, job_id = _record_job(conn, workspace_id, collection_id, item, storage_key)
    except errors.UniqueViolation:
        winner = find_active_document(conn, collection_id, item.upload_id)
        if winner is None:
            raise
        return _duplicate(winner)
    _send_job(job_id, document_id, collection_id, workspace_id, item.filename, storage_key)
    mark_published(conn, job_id)
    return QueueResult(document_id, job_id, item.filename, "queued")


def requeue_document(
    conn: psycopg.Connection, collection_id: UUID, candidate: RetryCandidate
) -> QueueResult | None:
    """Queue a failed or empty document again. Return None when another request got there first."""
    job_id = reset_for_retry(conn, collection_id, candidate)
    if job_id is None:
        return None
    _send_job(
        job_id,
        candidate.document_id,
        collection_id,
        candidate.workspace_id,
        candidate.filename,
        candidate.storage_key,
    )
    mark_published(conn, job_id)
    return QueueResult(candidate.document_id, job_id, candidate.filename, "queued")


def _duplicate(existing: ExistingDocument) -> QueueResult:
    """Describe an existing document as a duplicate. Its IDs and original name are reused."""
    return QueueResult(existing.document_id, existing.job_id, existing.filename, "duplicate")


def _record_job(
    conn: psycopg.Connection,
    workspace_id: str,
    collection_id: UUID,
    item: IngestItem,
    storage_key: str,
) -> tuple[str, str]:
    """Insert the document, job, and outbox rows and return their IDs."""
    return insert_queued(
        conn,
        workspace_id=workspace_id,
        collection_id=collection_id,
        item=item,
        storage_key=storage_key,
    )


def _send_job(
    job_id: str,
    document_id: str,
    collection_id: UUID,
    workspace_id: str,
    filename: str,
    storage_key: str,
) -> None:
    """Send one indexing job to the Celery worker."""
    index_document_task.delay(
        job_id, document_id, str(collection_id), workspace_id, filename, storage_key
    )
