"""Tests for the document retry route. Database, search, and queue are replaced by fakes."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import errors

from app.api import auth, upload_pipeline
from app.api.main import app
from app.api.routes import get_db
from app.db.jobs import RetryCandidate
from app.workers import ingest

SHA = "a" * 64


def candidate(status: str) -> RetryCandidate:
    """Return a document in the given status, with fixed queue fields."""
    return RetryCandidate(
        document_id=str(uuid4()),
        workspace_id=str(uuid4()),
        filename="dropout.pdf",
        content_hash=SHA,
        storage_key=f"collections/c/originals/{SHA}.pdf",
        status=status,
    )


class FakeTask:
    """Records each job sent to the queue instead of calling Celery."""

    def __init__(self) -> None:
        self.sent: list[tuple] = []

    def delay(self, *args) -> None:  # type: ignore[no-untyped-def]
        """Record the arguments of one queued job."""
        self.sent.append(args)


@pytest.fixture
def queue(monkeypatch: pytest.MonkeyPatch) -> FakeTask:
    """Replace the queue, the job write, and the publish mark. Every retry is allowed."""
    task = FakeTask()
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "owner")
    )
    monkeypatch.setattr(ingest, "index_document_task", task)
    monkeypatch.setattr(ingest, "mark_published", lambda conn, job_id: None)
    monkeypatch.setattr(ingest, "reset_for_retry", lambda conn, cid, cand: str(uuid4()))
    return task


@pytest.fixture
def client() -> TestClient:
    """Client with a placeholder database connection."""
    app.dependency_overrides[get_db] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def retry(client: TestClient, document_id: str):  # type: ignore[no-untyped-def]
    """Call the retry route for one document in a fixed collection."""
    return client.post(f"/collections/{uuid4()}/documents/{document_id}/retry")


def use_candidate(monkeypatch: pytest.MonkeyPatch, cand: RetryCandidate | None) -> None:
    """Make the document lookup return the given candidate, or None for an unknown document."""
    monkeypatch.setattr(upload_pipeline, "find_retry_candidate", lambda conn, cid, did: cand)


def test_failed_document_is_queued_again(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """A failed document is reset, queued with a new job, and returns 202."""
    cand = candidate("failed")
    use_candidate(monkeypatch, cand)
    response = retry(client, cand.document_id)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert len(queue.sent) == 1
    assert queue.sent[0][1] == cand.document_id


def test_ready_document_with_no_chunks_is_queued_again(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """A ready document with no searchable chunks is the empty-text case, so it can be retried."""
    cand = candidate("ready")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(upload_pipeline, "_chunk_count", lambda doc_id, settings: 0)
    assert retry(client, cand.document_id).status_code == 202
    assert len(queue.sent) == 1


def test_ready_document_with_chunks_is_not_retried(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """A ready document that has chunks is working, so a retry is refused."""
    cand = candidate("ready")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(upload_pipeline, "_chunk_count", lambda doc_id, settings: 5)
    assert retry(client, cand.document_id).status_code == 409
    assert queue.sent == []


@pytest.mark.parametrize("status", ["queued", "processing"])
def test_document_in_progress_is_not_retried(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask, status: str
) -> None:
    """A document that is still queued or running is not queued again."""
    cand = candidate(status)
    use_candidate(monkeypatch, cand)
    assert retry(client, cand.document_id).status_code == 409
    assert queue.sent == []


def test_unknown_document_returns_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """A document that is not in the collection returns 404."""
    use_candidate(monkeypatch, None)
    assert retry(client, str(uuid4())).status_code == 404
    assert queue.sent == []


def test_reader_cannot_retry(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    """A reader gets 403 and nothing is queued."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "reader")
    )
    assert retry(client, str(uuid4())).status_code == 403


def test_same_bytes_already_indexed_returns_409(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """If another unfailed document already has these bytes, the unique index blocks the retry."""
    cand = candidate("failed")
    use_candidate(monkeypatch, cand)

    def conflict(conn, cid, c):  # type: ignore[no-untyped-def]
        """Simulate the unique index rejecting the reset."""
        raise errors.UniqueViolation("duplicate content_hash")

    monkeypatch.setattr(ingest, "reset_for_retry", conflict)
    response = retry(client, cand.document_id)
    assert response.status_code == 409
    assert "already indexed" in response.json()["detail"]
    assert queue.sent == []


def test_concurrent_retry_returns_409(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """When another request already moved the document on, this retry is refused."""
    cand = candidate("failed")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(ingest, "reset_for_retry", lambda conn, cid, c: None)
    assert retry(client, cand.document_id).status_code == 409
    assert queue.sent == []


def reingest(client: TestClient, document_id: str):  # type: ignore[no-untyped-def]
    """Call the reingest route for one document in a fixed collection."""
    return client.post(f"/collections/{uuid4()}/documents/{document_id}/reingest")


def test_ready_document_with_chunks_can_be_reingested(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """Reingest queues a healthy ready document, which a plain retry refuses."""
    cand = candidate("ready")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(upload_pipeline, "_chunk_count", lambda doc_id, settings: 5)
    response = reingest(client, cand.document_id)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert len(queue.sent) == 1


@pytest.mark.parametrize("status", ["queued", "processing"])
def test_document_in_progress_is_not_reingested(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask, status: str
) -> None:
    """A document that is still queued or running is refused with 409."""
    cand = candidate(status)
    use_candidate(monkeypatch, cand)
    assert reingest(client, cand.document_id).status_code == 409
    assert queue.sent == []


def test_reader_cannot_reingest(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    """Reingest needs write access, like retry."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "reader")
    )
    assert reingest(client, str(uuid4())).status_code == 403


def test_documents_list_returns_each_document_with_its_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list route returns the collection's documents and needs only read access."""
    from datetime import UTC, datetime

    from app.api import routes
    from app.schema.models import DocumentOut

    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "viewer")
    )
    item = DocumentOut(
        document_id=uuid4(), filename="a.pdf", status="ready", updated_at=datetime.now(UTC)
    )
    monkeypatch.setattr(routes, "list_documents", lambda conn, cid: [item])
    response = client.get(f"/collections/{uuid4()}/documents")
    assert response.status_code == 200
    assert response.json()[0]["filename"] == "a.pdf" and response.json()[0]["status"] == "ready"
