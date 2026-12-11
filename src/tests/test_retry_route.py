"""Tests for the document retry route. Database, search, and queue are replaced by fakes."""

from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi.testclient import TestClient

from app.api import auth, upload_pipeline
from app.api.main import app
from app.api.routes import get_db
from app.db import jobs
from app.db.jobs import RetryCandidate
from app.workers import ingest

SHA = "a" * 64


def candidate(status: str) -> RetryCandidate:
    """Return a document in the given status, with fixed queue fields."""
    return RetryCandidate(
        document_id=str(uuid4()), workspace_id=str(uuid4()), filename="dropout.pdf",
        content_hash=SHA, storage_key=f"collections/c/originals/{SHA}.pdf", status=status,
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
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )
    monkeypatch.setattr(ingest, "index_document_task", task)
    monkeypatch.setattr(jobs, "mark_published", aresult(lambda conn, job_id: None))
    monkeypatch.setattr(jobs, "reset_for_retry", aresult(lambda conn, cid, cand: str(uuid4())))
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
    monkeypatch.setattr(
        upload_pipeline, "find_retry_candidate", aresult(lambda conn, cid, did: cand)
    )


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


def test_ready_document_with_chunks_is_not_retried(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """A ready document that has chunks is working, so a retry is refused."""
    cand = candidate("ready")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(upload_pipeline, "_chunk_count", aresult(lambda doc_id, settings: 5))
    assert retry(client, cand.document_id).status_code == 409
    assert queue.sent == []


def test_concurrent_retry_returns_409(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, queue: FakeTask
) -> None:
    """When another request already moved the document on, this retry is refused."""
    cand = candidate("failed")
    use_candidate(monkeypatch, cand)
    monkeypatch.setattr(jobs, "reset_for_retry", aresult(lambda conn, cid, c: None))
    assert retry(client, cand.document_id).status_code == 409
    assert queue.sent == []
