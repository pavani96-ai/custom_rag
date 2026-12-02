"""Tests for collection creation and upload routes. Database and storage are replaced by fakes."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import auth
from app.api import routes as routes
from app.api.main import app
from app.config.settings import get_settings
from app.exception_handling.exceptions import StorageError
from app.rag.storage.document_storage import LocalStorage

PDF_BYTES = b"%PDF-1.4\n% test document\n"


class FailingStorage:
    """Storage that always fails, to test the per-file error path."""

    def save(self, key: str, data: bytes) -> None:
        """Simulate a failed write."""
        raise StorageError("disk full")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Test client with a fake database and a temporary storage folder."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "owner")
    )
    app.dependency_overrides[routes.get_db] = lambda: None
    app.dependency_overrides[routes.get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_create_collection_returns_201(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A valid collection body is stored and returned with its id."""
    workspace_id = str(uuid4())
    monkeypatch.setattr(auth, "workspace_role", lambda conn, ws, uid: "editor")
    monkeypatch.setattr(
        routes,
        "insert_collection",
        lambda conn, ws, body: {"id": uuid4(), "workspace_id": ws, "title": body.title},
    )
    response = client.post(f"/workspaces/{workspace_id}/collections", json={"title": "Contracts"})
    assert response.status_code == 201
    assert response.json()["title"] == "Contracts"


def test_create_collection_rejects_empty_title(client: TestClient) -> None:
    """An empty title fails Pydantic validation before any database call."""
    response = client.post(f"/workspaces/{uuid4()}/collections", json={"title": ""})
    assert response.status_code == 422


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


def test_unsupported_type_is_rejected_without_storing(client: TestClient, tmp_path: Path) -> None:
    """A file type outside ALLOWED_EXTENSIONS is reported failed and nothing is written."""
    response = client.post(
        f"/collections/{uuid4()}/uploads",
        files=[("files", ("setup.exe", b"MZ", "application/octet-stream"))],
    )
    assert response.json()[0]["status"] == "failed"
    assert not any(tmp_path.rglob("*.exe"))


def test_text_file_is_stored_with_its_extension(client: TestClient, tmp_path: Path) -> None:
    """A plain-text upload is accepted and stored under its own extension."""
    collection_id = uuid4()
    response = client.post(
        f"/collections/{collection_id}/uploads",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    result = response.json()[0]
    assert result["status"] == "stored"
    assert (tmp_path / f"collections/{collection_id}/originals/{result['upload_id']}.txt").exists()


def test_pdf_extension_with_wrong_content_is_rejected(client: TestClient) -> None:
    """The PDF header is checked, not just the file name."""
    response = client.post(
        f"/collections/{uuid4()}/uploads",
        files=[("files", ("fake.pdf", b"not a pdf", "application/pdf"))],
    )
    assert response.json()[0]["status"] == "failed"


def test_storage_failure_reports_per_file_error(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A storage failure shows as a per-file error and no upload ID is issued."""
    app.dependency_overrides[routes.get_storage] = lambda: FailingStorage()
    response = client.post(
        f"/collections/{uuid4()}/uploads",
        files=[("files", ("report.pdf", PDF_BYTES, "application/pdf"))],
    )
    result = response.json()[0]
    assert result["status"] == "failed"
    assert result["error"] == "disk full"
    assert result["upload_id"] is None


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


def test_batch_within_total_size_is_stored(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """Files whose total size is within MAX_BATCH_BYTES are all stored."""
    monkeypatch.setenv("MAX_BATCH_BYTES", str(len(PDF_BYTES) * 2))
    get_settings.cache_clear()
    try:
        response = client.post(
            f"/collections/{uuid4()}/uploads",
            files=[
                ("files", ("a.pdf", PDF_BYTES, "application/pdf")),
                ("files", ("b.pdf", PDF_BYTES, "application/pdf")),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert response.status_code == 200
    assert [row["status"] for row in response.json()] == ["stored", "stored"]


def test_list_collections_returns_workspace_collections(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A workspace member gets the workspace's collections, with no database call."""
    workspace_id = uuid4()
    collection_id = uuid4()
    monkeypatch.setattr(auth, "workspace_role", lambda conn, ws, uid: "reader")
    monkeypatch.setattr(
        routes,
        "list_collections",
        lambda conn, ws: [{"id": collection_id, "workspace_id": ws, "title": "Contracts"}],
    )
    response = client.get(f"/workspaces/{workspace_id}/collections")
    assert response.status_code == 200
    assert response.json() == [
        {"id": str(collection_id), "workspace_id": str(workspace_id), "title": "Contracts"}
    ]


def test_list_collections_hides_other_workspaces(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A user who is not a member gets 404 and never reaches the query."""
    called = []
    monkeypatch.setattr(auth, "workspace_role", lambda conn, ws, uid: None)
    monkeypatch.setattr(routes, "list_collections", lambda conn, ws: called.append(ws) or [])
    response = client.get(f"/workspaces/{uuid4()}/collections")
    assert response.status_code == 404
    assert called == []
