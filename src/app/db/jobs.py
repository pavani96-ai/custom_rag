"""PostgreSQL access for ingest jobs: queueing, status changes, failures, and retries."""

from dataclasses import dataclass
from uuid import UUID, uuid4

from app.db.database import AsyncDb, Db
from app.schema.models import IngestItem

GENERIC_FAILURE = "Indexing failed. An operator can find details in the worker logs."
# Document status for each job status.
DOCUMENT_STATUS = {"running": "processing", "succeeded": "ready", "failed": "failed"}


@dataclass(frozen=True)
class ExistingDocument:
    """An unfailed document in the collection that already holds the same bytes."""

    document_id: str
    job_id: str
    filename: str


@dataclass(frozen=True)
class RetryCandidate:
    """A document in a collection and the fields the queue needs to index it again."""

    document_id: str
    workspace_id: str
    filename: str
    content_hash: str
    storage_key: str
    status: str


async def job_status(db: AsyncDb, collection_id: UUID, job_id: UUID) -> dict | None:
    """Return the job's status and document, or None when the job is not in this collection."""
    return await db.query_one(
        """
        SELECT id AS job_id, document_id, status, error_message FROM jobs
        WHERE id = %s AND collection_id = %s
        """,
        (job_id, collection_id),
    )


async def find_active_document(
    db: AsyncDb, collection_id: UUID, content_hash: str
) -> ExistingDocument | None:
    """Return the unfailed document with the same bytes in this collection, if any.

    Failed documents are ignored so a file that failed to index can be uploaded again.
    """
    row = await db.query_one(
        """
        SELECT d.id AS document_id, j.id AS job_id, d.filename FROM documents d
        JOIN jobs j ON j.document_id = d.id AND j.kind = 'index'
        WHERE d.collection_id = %s AND d.content_hash = %s
          AND d.status IN ('queued', 'processing', 'ready')
        ORDER BY j.created_at DESC
        LIMIT 1
        """,
        (collection_id, content_hash),
    )
    if row is None:
        return None
    return ExistingDocument(str(row["document_id"]), str(row["job_id"]), row["filename"])


async def insert_queued(
    db: AsyncDb, *, workspace_id: str, collection_id: UUID, item: IngestItem, storage_key: str,
) -> tuple[str, str]:
    """Insert the document, job, and outbox entry in one transaction. Return their IDs."""
    document_id = str(uuid4())
    job_id = str(uuid4())
    async with db.transaction():
        await _insert_document(db, workspace_id, collection_id, document_id, item, storage_key)
        await _insert_job_and_outbox(db, workspace_id, collection_id, document_id, job_id)
    return document_id, job_id


async def _insert_document(
    db: AsyncDb, workspace_id: str, collection_id: UUID, document_id: str, item: IngestItem,
    storage_key: str,
) -> None:
    """Insert the document row for a stored original."""
    await db.execute(
        """
        INSERT INTO documents
            (id, workspace_id, collection_id, filename, content_hash,
             storage_key, storage_generation, uploaded_at)
        VALUES (%s, %s, %s, %s, %s, %s, 'local', now())
        """,
        (document_id, workspace_id, collection_id, item.filename, item.upload_id, storage_key),
    )


async def _insert_job_and_outbox(
    db: AsyncDb, workspace_id: str, collection_id: UUID, document_id: str, job_id: str
) -> None:
    """Insert the indexing job and its outbox message for the document."""
    await db.execute(
        """
        INSERT INTO jobs (id, workspace_id, collection_id, document_id, kind)
        VALUES (%s, %s, %s, %s, 'index')
        """,
        (job_id, workspace_id, collection_id, document_id),
    )
    await db.execute(
        "INSERT INTO outbox (job_id, topic, payload) VALUES (%s, 'ingestion.index_document', "
        "jsonb_build_object('job_id', %s::text, 'document_id', %s::text))",
        (job_id, job_id, document_id),
    )


async def mark_published(db: AsyncDb, job_id: str) -> None:
    """Record that the queue accepted the job."""
    await db.execute(
        "UPDATE outbox SET published_at = now() WHERE job_id = %s AND published_at IS NULL",
        (job_id,),
    )


def set_status(db: Db, job_id: str, document_id: str, status: str) -> None:
    """Move the job and its document to a new status in one transaction."""
    with db.transaction():
        db.execute(
            "UPDATE jobs SET status = %s, updated_at = now() WHERE id = %s", (status, job_id)
        )
        db.execute(
            "UPDATE documents SET status = %s, updated_at = now() WHERE id = %s",
            (DOCUMENT_STATUS[status], document_id),
        )


def record_failure(db: Db, job_id: str, document_id: str, message: str = GENERIC_FAILURE) -> None:
    """Mark the job and document failed with a safe message. Raw errors stay in worker logs."""
    with db.transaction():
        db.execute(
            "UPDATE jobs SET status = 'failed', error_message = %s, updated_at = now() "
            "WHERE id = %s",
            (message, job_id),
        )
        db.execute(
            "UPDATE documents SET status = 'failed', error_message = %s, updated_at = now() "
            "WHERE id = %s",
            (message, document_id),
        )


def record_success(db: Db, job_id: str, document_id: str, pages: int) -> None:
    """Store the page count and mark the job and document as finished."""
    db.execute("UPDATE documents SET page_count = %s WHERE id = %s", (pages, document_id))
    set_status(db, job_id, document_id, "succeeded")


async def find_retry_candidate(
    db: AsyncDb, collection_id: UUID, document_id: UUID
) -> RetryCandidate | None:
    """Return the document with its queue fields, or None when it is not in this collection."""
    row = await db.query_one(
        """
        SELECT id AS document_id, workspace_id, filename, content_hash, storage_key, status
        FROM documents WHERE id = %s AND collection_id = %s
        """,
        (document_id, collection_id),
    )
    if row is None:
        return None
    return RetryCandidate(**{name: str(value) for name, value in row.items()})


async def reset_for_retry(
    db: AsyncDb, collection_id: UUID, candidate: RetryCandidate
) -> str | None:
    """Set a failed or ready document back to queued with a new job. Return the job ID.

    Return None when the document was already moved on by another request. The update only
    matches rows that are still failed or ready, so two retries cannot both queue it.
    """
    job_id = str(uuid4())
    async with db.transaction():
        moved = await db.execute(
            """
            UPDATE documents SET status = 'queued', error_message = NULL, updated_at = now()
            WHERE id = %s AND status IN ('failed', 'ready')
            """,
            (candidate.document_id,),
        )
        if not moved:
            return None
        await _insert_job_and_outbox(
            db, candidate.workspace_id, collection_id, candidate.document_id, job_id
        )
    return job_id
