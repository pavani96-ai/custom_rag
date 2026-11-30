"""Tests for the ingest route. Database and queue are replaced by fakes."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import errors

from app.api import auth
from app.api import routes as routes
from app.api.main import app
from app.api.routes import get_db, get_storage
from app.config.settings import get_settings
from app.db.jobs import ExistingDocument
from app.rag.storage.document_storage import LocalStorage
from app.workers import ingest

SHA = "a" * 64


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace the queue and DB writes. Records each queued job."""
    calls: list[tuple] = []
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "owner")
    )
    monkeypatch.setattr(
        ingest,
        "insert_queued",
        lambda conn, **kwargs: (str(uuid4()), str(uuid4())),
    )
    monkeypatch.setattr(ingest, "mark_published", lambda conn, job_id: None)
    monkeypatch.setattr(ingest, "find_active_document", lambda conn, cid, digest: None)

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

    def fake_insert(conn, *, workspace_id, collection_id, item, storage_key):  # type: ignore[no-untyped-def]
        document_id, job_id = str(uuid4()), str(uuid4())
        key = (str(collection_id), item.upload_id)
        store[key] = ExistingDocument(document_id, job_id, item.filename)
        return document_id, job_id

    def fake_find(conn, collection_id, content_hash):  # type: ignore[no-untyped-def]
        return store.get((str(collection_id), content_hash))

    monkeypatch.setattr(ingest, "insert_queued", fake_insert)
    monkeypatch.setattr(ingest, "find_active_document", fake_find)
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


def test_identical_upload_under_new_name_reports_existing_name(
    client: TestClient, tmp_path: Path, queued, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """A duplicate reports the name the content is already indexed under, not the new name."""
    _fake_document_store(monkeypatch)
    collection_id = uuid4()
    key = f"collections/{collection_id}/originals/{SHA}.pdf"
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(b"%PDF-1.4")
    url = f"/collections/{collection_id}/documents/ingest"
    client.post(url, json={"documents": [{"upload_id": SHA, "filename": "old.pdf"}]})
    response = client.post(url, json={"documents": [{"upload_id": SHA, "filename": "new.pdf"}]})
    assert response.json()[0]["status"] == "duplicate"
    assert response.json()[0]["filename"] == "old.pdf"


def test_concurrent_identical_upload_reuses_the_winner(
    client: TestClient, tmp_path: Path, queued, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """When another request wins the insert race, this one reports duplicate and queues nothing."""
    collection_id = uuid4()
    winner = ExistingDocument(str(uuid4()), str(uuid4()), "first.pdf")
    lookups = iter([None, winner])
    monkeypatch.setattr(ingest, "find_active_document", lambda conn, cid, digest: next(lookups))

    def lose_race(conn, **kwargs):  # type: ignore[no-untyped-def]
        raise errors.UniqueViolation("duplicate key value violates unique constraint")

    monkeypatch.setattr(ingest, "insert_queued", lose_race)
    key = f"collections/{collection_id}/originals/{SHA}.pdf"
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(b"%PDF-1.4")
    response = client.post(
        f"/collections/{collection_id}/documents/ingest",
        json={"documents": [{"upload_id": SHA, "filename": "second.pdf"}]},
    )
    result = response.json()[0]
    assert result["status"] == "duplicate"
    assert result["document_id"] == winner.document_id
    assert result["filename"] == "first.pdf"
    assert queued == []


def test_same_bytes_in_another_collection_queues_its_own_job(
    client: TestClient, tmp_path: Path, queued, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """Collections stay independent: the same file is indexed once per collection."""
    _fake_document_store(monkeypatch)
    body = {"documents": [{"upload_id": SHA, "filename": "report.pdf"}]}
    for collection_id in (uuid4(), uuid4()):
        key = f"collections/{collection_id}/originals/{SHA}.pdf"
        (tmp_path / key).parent.mkdir(parents=True)
        (tmp_path / key).write_bytes(b"%PDF-1.4")
        response = client.post(f"/collections/{collection_id}/documents/ingest", json=body)
        assert response.json()[0]["status"] == "queued"
    assert len(queued) == 2


def test_ingest_rejects_original_not_in_storage(client: TestClient, queued) -> None:  # type: ignore[no-untyped-def]
    """An upload ID with no stored file gets a 409 and nothing is queued."""
    response = client.post(
        f"/collections/{uuid4()}/documents/ingest",
        json={"documents": [{"upload_id": SHA, "filename": "report.pdf"}]},
    )
    assert response.status_code == 409
    assert queued == []


def test_ingest_rejects_bad_upload_id(client: TestClient) -> None:
    """A malformed upload ID fails validation before any lookup."""
    response = client.post(
        f"/collections/{uuid4()}/documents/ingest",
        json={"documents": [{"upload_id": "../etc", "filename": "x.pdf"}]},
    )
    assert response.status_code == 422


def test_ingest_rejects_batch_over_configured_limit(
    client: TestClient, queued, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """A batch larger than MAX_BATCH_FILES gets a 422 and nothing is queued."""
    monkeypatch.setenv("MAX_BATCH_FILES", "1")
    get_settings.cache_clear()
    try:
        documents = [{"upload_id": SHA, "filename": "a.pdf"}] * 2
        response = client.post(
            f"/collections/{uuid4()}/documents/ingest", json={"documents": documents}
        )
    finally:
        get_settings.cache_clear()
    assert response.status_code == 422
    assert queued == []
