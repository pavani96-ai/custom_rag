"""Tests for collection and workspace authorization. Database access is replaced by fakes."""

from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import auth
from app.api.google_identity import verify_google_token
from app.api.main import app
from app.api.routes import get_db, get_storage
from app.config.settings import Settings
from app.rag.storage.document_storage import LocalStorage


@pytest.fixture
def client(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    """Test client with the database and storage replaced by fakes."""
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_non_member_gets_404_for_collection(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A user outside the collection's workspace gets 404, the same as an unknown collection."""
    monkeypatch.setattr(auth, "collection_membership", lambda conn, cid, uid: None)
    with pytest.raises(HTTPException) as caught:
        auth.authorize_collection(None, uuid4(), uuid4(), write=False)  # type: ignore[arg-type]
    assert caught.value.status_code == 404


def test_reader_is_refused_write_access(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A reader may read a collection but not change it."""
    workspace = str(uuid4())
    monkeypatch.setattr(auth, "collection_membership", lambda conn, cid, uid: (workspace, "reader"))
    assert auth.authorize_collection(None, uuid4(), uuid4()) == workspace  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as caught:
        auth.authorize_collection(None, uuid4(), uuid4(), write=True)  # type: ignore[arg-type]
    assert caught.value.status_code == 403


def test_editor_may_write(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Editors and owners pass the write check."""
    monkeypatch.setattr(auth, "collection_membership", lambda conn, cid, uid: ("ws", "editor"))
    assert auth.authorize_collection(None, uuid4(), uuid4(), write=True) == "ws"  # type: ignore[arg-type]


def test_reader_cannot_upload(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Uploads need a write role, so a reader gets 403 before any file is stored."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "reader")
    )
    response = client.post(
        f"/collections/{uuid4()}/uploads",
        files={"files": ("a.pdf", b"%PDF-1.4\n", "application/pdf")},
    )
    assert response.status_code == 403


def test_reader_cannot_queue_ingest(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Ingest needs a write role."""
    monkeypatch.setattr(
        auth, "collection_membership", lambda conn, cid, uid: (str(uuid4()), "reader")
    )
    response = client.post(
        f"/collections/{uuid4()}/documents/ingest",
        json={"documents": [{"upload_id": "a" * 64, "filename": "a.pdf"}]},
    )
    assert response.status_code == 403


def test_outsider_search_is_404(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A user with no membership cannot search a collection."""
    monkeypatch.setattr(auth, "collection_membership", lambda conn, cid, uid: None)
    response = client.post(f"/collections/{uuid4()}/search", json={"query": "anything"})
    assert response.status_code == 404


def test_original_requires_membership(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The stored original is returned only to members of the collection."""
    monkeypatch.setattr(auth, "collection_membership", lambda conn, cid, uid: None)
    response = client.get(f"/collections/{uuid4()}/documents/{uuid4()}/original")
    assert response.status_code == 404


def test_no_token_locally_uses_dev_user() -> None:
    """Local development without a token acts as the dev fixture user."""
    settings = Settings(app_mode="local", allow_dev_user=True)
    assert auth.current_user_id(None, settings, None) == settings.dev_user_id  # type: ignore[arg-type]


def test_no_token_in_cloud_is_401() -> None:
    """Cloud mode never falls back to the dev user."""
    settings = Settings(app_mode="cloud", allow_dev_user=True)
    with pytest.raises(HTTPException) as caught:
        auth.current_user_id(None, settings, None)  # type: ignore[arg-type]
    assert caught.value.status_code == 401


def test_no_token_with_dev_user_off_is_401() -> None:
    """With ALLOW_DEV_USER off, even local requests must sign in."""
    settings = Settings(app_mode="local", allow_dev_user=False)
    with pytest.raises(HTTPException) as caught:
        auth.current_user_id(None, settings, None)  # type: ignore[arg-type]
    assert caught.value.status_code == 401


def test_valid_token_maps_to_user(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A verified Google token is mapped to the user row for its email."""
    user = uuid4()
    monkeypatch.setattr(
        auth,
        "verify_google_token",
        lambda token, client_id: {"email": "a@gmail.com", "name": "Ada"},
    )
    monkeypatch.setattr(auth, "upsert_user", lambda conn, email, name: user)
    settings = Settings(app_mode="cloud", google_oauth_client_id="client")
    assert auth.current_user_id("Bearer abc", settings, None) == user  # type: ignore[arg-type]


def test_invalid_token_is_401(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A token Google does not verify is rejected before any database write."""
    from google.oauth2 import id_token

    def reject(token, request, audience):  # type: ignore[no-untyped-def]
        raise ValueError("Token expired")

    monkeypatch.setattr(id_token, "verify_oauth2_token", reject)
    with pytest.raises(HTTPException) as caught:
        verify_google_token("bad", "client")
    assert caught.value.status_code == 401


def test_unverified_email_is_401(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Tokens whose email is not verified are refused."""
    from google.oauth2 import id_token

    monkeypatch.setattr(
        id_token,
        "verify_oauth2_token",
        lambda token, request, audience: {"email": "a@gmail.com", "email_verified": False},
    )
    with pytest.raises(HTTPException) as caught:
        verify_google_token("tok", "client")
    assert caught.value.status_code == 401


def test_missing_client_id_is_401() -> None:
    """Without a configured client ID, sign-in cannot succeed."""
    with pytest.raises(HTTPException) as caught:
        verify_google_token("tok", "")
    assert caught.value.status_code == 401


@pytest.mark.parametrize(
    ("header", "expected"),
    [("Bearer abc", "abc"), ("Bearer  ", None), ("Basic abc", None), (None, None)],
)
def test_bearer_token_parsing(header: str | None, expected: str | None) -> None:
    """Only a non-empty Bearer token is accepted."""
    assert auth.bearer_token(header) == expected
