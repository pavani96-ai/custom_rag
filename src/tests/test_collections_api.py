"""Tests for collection creation and upload routes. Database and storage are replaced by fakes."""

from pathlib import Path
from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi.testclient import TestClient

from app.api import auth
from app.api import routes as routes
from app.api.main import app
from app.config.settings import get_settings
from app.rag.storage.document_storage import LocalStorage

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
