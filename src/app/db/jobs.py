"""PostgreSQL access for ingest job status. The worker writes the status; this only reads it."""

from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg

from app.schema.models import IngestItem


def job_status(conn: psycopg.Connection, collection_id: UUID, job_id: UUID) -> dict | None:
    """Return the job's status and document, or None when the job is not in this collection."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, status, error_message FROM jobs
            WHERE id = %s AND collection_id = %s
            """,
            (job_id, collection_id),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return {"job_id": row[0], "document_id": row[1], "status": row[2], "error_message": row[3]}


@dataclass(frozen=True)
class ExistingDocument:
    """An unfailed document in the collection that already holds the same bytes."""

    document_id: str
    job_id: str
    filename: str


def find_active_document(
    conn: psycopg.Connection, collection_id: UUID, content_hash: str
) -> ExistingDocument | None:
    """Return the unfailed document with the same bytes in this collection, if any.

    Failed documents are ignored so a file that failed to index can be uploaded again.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.id, j.id, d.filename FROM documents d
            JOIN jobs j ON j.document_id = d.id AND j.kind = 'index'
            WHERE d.collection_id = %s AND d.content_hash = %s
              AND d.status IN ('queued', 'processing', 'ready')
            ORDER BY j.created_at DESC
            LIMIT 1
            """,
            (collection_id, content_hash),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return ExistingDocument(document_id=str(row[0]), job_id=str(row[1]), filename=row[2])


def insert_queued(
    conn: psycopg.Connection,
    *,
    workspace_id: str,
    collection_id: UUID,
    item: IngestItem,
    storage_key: str,
) -> tuple[str, str]:
    """Insert the document, job, and outbox entry in one transaction. Return their IDs."""
    document_id = str(uuid4())
    job_id = str(uuid4())
    with conn.transaction(), conn.cursor() as cur:
        _insert_document(cur, workspace_id, collection_id, document_id, item, storage_key)
        _insert_job_and_outbox(cur, workspace_id, collection_id, document_id, job_id)
    return document_id, job_id


def _insert_document(
    cur: psycopg.Cursor,
    workspace_id: str,
    collection_id: UUID,
    document_id: str,
    item: IngestItem,
    storage_key: str,
) -> None:
    """Insert the document row for a stored original."""
    cur.execute(
        """
        INSERT INTO documents
            (id, workspace_id, collection_id, filename, content_hash,
             storage_key, storage_generation, uploaded_at)
        VALUES (%s, %s, %s, %s, %s, %s, 'local', now())
        """,
        (document_id, workspace_id, collection_id, item.filename, item.upload_id, storage_key),
    )


def _insert_job_and_outbox(
    cur: psycopg.Cursor, workspace_id: str, collection_id: UUID, document_id: str, job_id: str
) -> None:
    """Insert the indexing job and its outbox message for the document."""
    cur.execute(
        """
        INSERT INTO jobs (id, workspace_id, collection_id, document_id, kind)
        VALUES (%s, %s, %s, %s, 'index')
        """,
        (job_id, workspace_id, collection_id, document_id),
    )
    cur.execute(
        "INSERT INTO outbox (job_id, topic, payload) VALUES (%s, 'ingestion.index_document', "
        "jsonb_build_object('job_id', %s::text, 'document_id', %s::text))",
        (job_id, job_id, document_id),
    )


def mark_published(conn: psycopg.Connection, job_id: str) -> None:
    """Record that the queue accepted the job."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE outbox SET published_at = now() WHERE job_id = %s AND published_at IS NULL",
            (job_id,),
        )


def set_status(conn: psycopg.Connection, job_id: str, document_id: str, status: str) -> None:
    """Move the job and its document to a new status in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "UPDATE jobs SET status = %s, updated_at = now() WHERE id = %s",
            (status, job_id),
        )
        cur.execute(
            "UPDATE documents SET status = %s, updated_at = now() WHERE id = %s",
            (_document_status(status), document_id),
        )


def _document_status(job_status: str) -> str:
    """Map a job status to the document status the UI shows."""
    return {"running": "processing", "succeeded": "ready", "failed": "failed"}[job_status]


GENERIC_FAILURE = "Indexing failed. An operator can find details in the worker logs."


def record_failure(
    conn: psycopg.Connection, job_id: str, document_id: str, message: str = GENERIC_FAILURE
) -> None:
    """Mark the job and document failed with a safe message. Raw errors stay in worker logs."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "UPDATE jobs SET status = 'failed', error_message = %s, updated_at = now() "
            "WHERE id = %s",
            (message, job_id),
        )
        cur.execute(
            "UPDATE documents SET status = 'failed', error_message = %s, updated_at = now() "
            "WHERE id = %s",
            (message, document_id),
        )


def record_success(conn: psycopg.Connection, job_id: str, document_id: str, pages: int) -> None:
    """Store the page count and mark the job and document as finished."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("UPDATE documents SET page_count = %s WHERE id = %s", (pages, document_id))
    set_status(conn, job_id, document_id, "succeeded")


@dataclass(frozen=True)
class RetryCandidate:
    """A document in a collection and the fields the queue needs to index it again."""

    document_id: str
    workspace_id: str
    filename: str
    content_hash: str
    storage_key: str
    status: str


def find_retry_candidate(
    conn: psycopg.Connection, collection_id: UUID, document_id: UUID
) -> RetryCandidate | None:
    """Return the document with its queue fields, or None when it is not in this collection."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, workspace_id, filename, content_hash, storage_key, status
            FROM documents WHERE id = %s AND collection_id = %s
            """,
            (document_id, collection_id),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return RetryCandidate(*(str(value) for value in row))


def reset_for_retry(
    conn: psycopg.Connection, collection_id: UUID, candidate: RetryCandidate
) -> str | None:
    """Set a failed or ready document back to queued with a new job. Return the job ID.

    Return None when the document was already moved on by another request. The update only
    matches rows that are still failed or ready, so two retries cannot both queue it.
    """
    job_id = str(uuid4())
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents SET status = 'queued', error_message = NULL, updated_at = now()
            WHERE id = %s AND status IN ('failed', 'ready')
            RETURNING id
            """,
            (candidate.document_id,),
        )
        if cur.fetchone() is None:
            return None
        _insert_job_and_outbox(
            cur, candidate.workspace_id, collection_id, candidate.document_id, job_id
        )
    return job_id
