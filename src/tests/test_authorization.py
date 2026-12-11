"""Tests for collection and workspace authorization. Database access is replaced by fakes."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from async_fakes import aresult
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import auth
from app.api.google_identity import verify_google_token
from app.api.main import app
from app.api.routes import get_db, get_storage
from app.config.settings import Settings
from app.rag.storage.document_storage import LocalStorage

pytestmark = pytest.mark.anyio


@pytest.fixture
def client(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    """Test client with the database and storage replaced by fakes."""
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


async def test_non_member_gets_404_for_collection(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A user outside the collection's workspace gets 404, the same as an unknown collection."""
    monkeypatch.setattr(auth, "collection_membership", aresult(lambda conn, cid, uid: None))
    with pytest.raises(HTTPException) as caught:
        await auth.authorize_collection(None, uuid4(), uuid4(), write=False)  # type: ignore[arg-type]
    assert caught.value.status_code == 404


async def test_reader_is_refused_write_access(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A reader may read a collection but not change it."""
    workspace = str(uuid4())
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (workspace, "reader"))
    )
    assert await auth.authorize_collection(None, uuid4(), uuid4()) == workspace  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as caught:
        await auth.authorize_collection(None, uuid4(), uuid4(), write=True)  # type: ignore[arg-type]
    assert caught.value.status_code == 403


def test_outsider_search_is_404(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A user with no membership cannot search a collection."""
    monkeypatch.setattr(auth, "collection_membership", aresult(lambda conn, cid, uid: None))
    response = client.post(f"/collections/{uuid4()}/search", json={"query": "anything"})
    assert response.status_code == 404


async def test_no_token_in_cloud_is_401() -> None:
    """Cloud mode never falls back to the dev user."""
    settings = Settings(app_mode="cloud", allow_dev_user=True)
    with pytest.raises(HTTPException) as caught:
        await auth.current_user_id(Mock(), None, settings, None)  # type: ignore[arg-type]
    assert caught.value.status_code == 401


async def test_valid_token_maps_to_user(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A verified Google token is mapped to the user row for its email."""
    user = uuid4()
    monkeypatch.setattr(
        auth, "verify_google_token",
        aresult(lambda token, client_id: {"email": "a@gmail.com", "name": "Ada"}),
    )
    monkeypatch.setattr(auth, "upsert_user", aresult(lambda conn, email, name: user))
    settings = Settings(app_mode="cloud", google_oauth_client_id="client")
    assert await auth.current_user_id(Mock(), "Bearer abc", settings, None) == user  # type: ignore[arg-type]


async def test_invalid_token_is_401(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A token Google does not verify is rejected before any database write."""
    from app.api import google_identity

    def reject(token, certs, audience):  # type: ignore[no-untyped-def]
        raise ValueError("Token expired")

    monkeypatch.setattr(google_identity, "signing_certs", aresult(lambda settings: {}))
    monkeypatch.setattr(google_identity.jwt, "decode", reject)
    settings = Settings(google_oauth_client_id="client")
    with pytest.raises(HTTPException) as caught:
        await verify_google_token("bad", settings)
    assert caught.value.status_code == 401


def test_me_returns_the_callers_user_id(client: TestClient) -> None:
    """/me answers with the user ID the verified token (or the dev user) resolved to."""
    user = uuid4()
    app.dependency_overrides[auth.current_user_id] = lambda: user
    response = client.get("/me")
    assert response.status_code == 200 and response.json() == {"user_id": str(user)}
