"""Tests for collection creation and upload routes. Database and storage are replaced by fakes."""

from pathlib import Path
from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi.testclient import TestClient

from app.api import auth, collection_delete, document_delete
from app.api import routes as routes
from app.api.main import app
from app.config.settings import get_settings
from app.db import collections as collection_db
from app.db import document_removal
from app.db.jobs import RetryCandidate
from app.rag.storage.document_storage import LocalStorage
from app.schema import models

PDF_BYTES = b"%PDF-1.4\n% test document\n"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Test client with a fake database and a temporary storage folder."""
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )
    app.dependency_overrides[routes.get_db] = lambda: None
    app.dependency_overrides[routes.get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_valid_pdf_is_stored(client: TestClient, tmp_path: Path) -> None:
    """A PDF is written to the storage folder and reported as stored."""
    collection_id = uuid4()
    response = client.post(
        f"/collections/{collection_id}/uploads",
        files=[("files", ("report.pdf", PDF_BYTES, "application/pdf"))],
    )
    result = response.json()[0]
    assert result["status"] == "stored"
    assert result["upload_id"] is not None
    assert (tmp_path / f"collections/{collection_id}/originals/{result['upload_id']}.pdf").exists()


def test_pdf_extension_with_wrong_content_is_rejected(client: TestClient) -> None:
    """The PDF header is checked, not just the file name."""
    response = client.post(
        f"/collections/{uuid4()}/uploads",
        files=[("files", ("fake.pdf", b"not a pdf", "application/pdf"))],
    )
    assert response.json()[0]["status"] == "failed"


def test_batch_over_total_size_is_rejected_and_nothing_stored(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """Files over MAX_BATCH_BYTES together get 413 and nothing is stored."""
    monkeypatch.setenv("MAX_BATCH_BYTES", str(len(PDF_BYTES) * 2 - 1))
    get_settings.cache_clear()
    try:
        collection_id = uuid4()
        response = client.post(
            f"/collections/{collection_id}/uploads",
            files=[
                ("files", ("a.pdf", PDF_BYTES, "application/pdf")),
                ("files", ("b.pdf", PDF_BYTES, "application/pdf")),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert response.status_code == 413
    assert not (tmp_path / f"collections/{collection_id}").exists()


def test_the_research_flag_is_read_and_set_per_collection(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET returns a collection's flag; PUT changes it; a new collection starts as not research."""
    collection_id = uuid4()
    row = {"id": collection_id, "workspace_id": uuid4(), "title": "Papers", "research": False}
    monkeypatch.setattr(collection_db, "get_collection", aresult(lambda db, cid: row))
    assert client.get(f"/collections/{collection_id}").json()["research"] is False

    monkeypatch.setattr(
        collection_db, "set_collection_research",
        aresult(lambda db, cid, research: {**row, "research": research}),
    )
    response = client.put(f"/collections/{collection_id}/research", json={"research": True})
    assert response.status_code == 200 and response.json()["research"] is True
    assert models.CollectionIn(title="Mine").research is False


def _fake_removal(monkeypatch: pytest.MonkeyPatch, status: str, calls: list[str]) -> str:
    """Fake the document lookup and every delete step; return the stored original's key."""
    key = "collections/c/originals/abc.pdf"
    candidate = RetryCandidate("d", "w", "paper.pdf", "hash", key, status)
    monkeypatch.setattr(document_delete, "find_retry_candidate", aresult(lambda *a: candidate))

    class FakeChunks:
        """Records the chunk delete."""

        async def delete_document(self, document_id: str) -> int:
            """Record the call."""
            calls.append("chunks")
            return 3

    monkeypatch.setattr(document_delete, "get_async_chunk_store", lambda settings: FakeChunks())

    async def tables(db, document_id) -> int:
        """Record the table drop."""
        calls.append("tables")
        return 0

    async def shared(db, document_id, storage_key) -> int:
        """No other document uses the original."""
        return 0

    async def row(db, collection_id, document_id) -> bool:
        """Record the row delete."""
        calls.append("row")
        return True

    monkeypatch.setattr(document_removal, "drop_document_tables", tables)
    monkeypatch.setattr(document_removal, "other_documents_with_original", shared)
    monkeypatch.setattr(document_removal, "delete_document_row", row)
    return key


def test_delete_document_removes_every_copy_row_last(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE removes chunks, tables, the stored original, then the row (204)."""
    calls: list[str] = []
    key = _fake_removal(monkeypatch, "ready", calls)
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(PDF_BYTES)
    response = client.delete(f"/collections/{uuid4()}/documents/{uuid4()}")
    assert response.status_code == 204
    assert calls == ["chunks", "tables", "row"]
    assert not (tmp_path / key).exists()


def test_delete_document_refuses_one_that_is_being_indexed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued or processing document is refused with 409 and nothing is deleted."""
    calls: list[str] = []
    _fake_removal(monkeypatch, "processing", calls)
    response = client.delete(f"/collections/{uuid4()}/documents/{uuid4()}")
    assert response.status_code == 409
    assert calls == []


def test_delete_unknown_document_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document that is not in the collection gives 404."""
    monkeypatch.setattr(document_delete, "find_retry_candidate", aresult(lambda *a: None))
    assert client.delete(f"/collections/{uuid4()}/documents/{uuid4()}").status_code == 404


def _fake_collection_removal(monkeypatch: pytest.MonkeyPatch, status: str, calls: list) -> None:
    """Fake the collection's document list and every delete step, recording the order."""
    item = models.DocumentOut(
        document_id=uuid4(), filename="a.pdf", status=status, updated_at="2026-12-11T00:00:00Z"
    )
    monkeypatch.setattr(collection_delete, "list_documents", aresult(lambda *a: [item]))

    async def one(db, storage, settings, collection_id, document_id) -> None:
        """Record the document delete."""
        calls.append("document")

    class FakeChunks:
        """Records the sweep for chunks no document row owns."""

        async def delete_collection(self, collection_id: str) -> int:
            """Record the call."""
            calls.append("stray")
            return 2

    async def role(db, collection_id) -> bool:
        """Record the role drop."""
        calls.append("role")
        return True

    async def row(db, collection_id) -> bool:
        """Record the row delete."""
        calls.append("row")
        return True

    monkeypatch.setattr(document_delete, "delete_document", one)
    monkeypatch.setattr(collection_delete, "get_async_chunk_store", lambda s: FakeChunks())
    monkeypatch.setattr(document_removal, "drop_collection_role", role)
    monkeypatch.setattr(document_removal, "delete_collection_row", row)


def test_delete_collection_removes_documents_then_the_row_last(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE on a collection removes each document, stray chunks, the role, then the row."""
    calls: list = []
    _fake_collection_removal(monkeypatch, "ready", calls)
    assert client.delete(f"/collections/{uuid4()}").status_code == 204
    assert calls == ["document", "stray", "role", "row"]


def test_delete_collection_refuses_while_a_document_is_indexing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued or processing document gives 409 and nothing is deleted."""
    calls: list = []
    _fake_collection_removal(monkeypatch, "queued", calls)
    assert client.delete(f"/collections/{uuid4()}").status_code == 409
    assert calls == []


def test_purge_expired_deletes_old_collections_and_skips_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daily purge deletes each expired collection and goes on after one that fails."""
    import asyncio
    from contextlib import asynccontextmanager

    first, second = uuid4(), uuid4()
    deleted: list = []

    @asynccontextmanager
    async def fake_db(url):
        """Stand in for the database connection."""
        yield object()

    async def delete(db, storage, settings, collection_id) -> None:
        """Fail the first collection, record the second."""
        if collection_id == first:
            raise RuntimeError("boom")
        deleted.append(collection_id)

    async def nothing() -> None:
        """Stand in for closing the chunk stores."""

    monkeypatch.setattr(collection_delete, "connect_async_db", fake_db)
    monkeypatch.setattr(collection_delete, "build_storage", lambda settings: None)
    expired = aresult(lambda *a: [first, second])
    monkeypatch.setattr(collection_delete, "expired_collection_ids", expired)
    monkeypatch.setattr(collection_delete, "delete_collection", delete)
    monkeypatch.setattr(collection_delete, "close_async_chunk_stores", nothing)
    settings = get_settings().model_copy(update={"collection_retention_days": 60})
    assert asyncio.run(collection_delete.purge_expired(settings)) == 1
    assert deleted == [second]
    off = settings.model_copy(update={"collection_retention_days": 0})
    assert asyncio.run(collection_delete.purge_expired(off)) == 0
