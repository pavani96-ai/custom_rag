"""Tests for the ingest route. Database and queue are replaced by fakes."""

from pathlib import Path
from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi.testclient import TestClient

from app.api import auth
from app.api import routes as routes
from app.api.main import app
from app.api.routes import get_db, get_storage
from app.db import jobs
from app.db.jobs import ExistingDocument
from app.rag.storage.document_storage import LocalStorage
from app.workers import ingest

SHA = "a" * 64


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace the queue and DB writes. Records each queued job."""
    calls: list[tuple] = []
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )
    monkeypatch.setattr(
        jobs, "insert_queued", aresult(lambda conn, **kwargs: (str(uuid4()), str(uuid4()))),
    )
    monkeypatch.setattr(jobs, "mark_published", aresult(lambda conn, job_id: None))
    monkeypatch.setattr(jobs, "find_active_document", aresult(lambda conn, cid, digest: None))

    class FakeTask:
        def delay(self, *args):  # type: ignore[no-untyped-def]
            calls.append(args)

    monkeypatch.setattr(ingest, "index_document_task", FakeTask())
    return calls


@pytest.fixture
def client(tmp_path: Path, queued) -> TestClient:  # type: ignore[no-untyped-def]
    """Client wired to a temporary storage folder and no real database."""
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ingest_queues_stored_original(client: TestClient, tmp_path: Path, queued) -> None:  # type: ignore[no-untyped-def]
    """A stored original is queued and the response returns 202 with job IDs."""
    collection_id = uuid4()
    key = f"collections/{collection_id}/originals/{SHA}.pdf"
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(b"%PDF-1.4")
    response = client.post(
        f"/collections/{collection_id}/documents/ingest",
        json={"documents": [{"upload_id": SHA, "filename": "report.pdf"}]},
    )
    assert response.status_code == 202
    assert response.json()[0]["status"] == "queued"
    assert len(queued) == 1


def _fake_document_store(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[tuple[str, str], ExistingDocument]:
    """Replace the lookup and insert with an in-memory store keyed by collection and hash."""
    store: dict[tuple[str, str], ExistingDocument] = {}

    async def fake_insert(conn, *, workspace_id, collection_id, item, storage_key):  # type: ignore[no-untyped-def]
        document_id, job_id = str(uuid4()), str(uuid4())
        key = (str(collection_id), item.upload_id)
        store[key] = ExistingDocument(document_id, job_id, item.filename)
        return document_id, job_id

    async def fake_find(conn, collection_id, content_hash):  # type: ignore[no-untyped-def]
        return store.get((str(collection_id), content_hash))

    monkeypatch.setattr(jobs, "insert_queued", fake_insert)
    monkeypatch.setattr(jobs, "find_active_document", fake_find)
    return store


def test_same_bytes_twice_in_one_collection_queues_one_job(
    client: TestClient, tmp_path: Path, queued, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """A second upload with the same SHA-256 reuses the document and queues no new job."""
    _fake_document_store(monkeypatch)
    collection_id = uuid4()
    key = f"collections/{collection_id}/originals/{SHA}.pdf"
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(b"%PDF-1.4")
    body = {"documents": [{"upload_id": SHA, "filename": "report.pdf"}]}
    url = f"/collections/{collection_id}/documents/ingest"
    first = client.post(url, json=body).json()[0]
    second = client.post(url, json=body).json()[0]
    assert first["status"] == "queued"
    assert second["status"] == "duplicate"
    assert second["document_id"] == first["document_id"]
    assert second["job_id"] == first["job_id"]
    assert second["filename"] == "report.pdf"
    assert len(queued) == 1
