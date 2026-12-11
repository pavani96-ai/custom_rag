"""Tests for uploading by web link: the safety checks, the download, and the route."""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from async_fakes import aresult
from fastapi.testclient import TestClient

from app.api import auth
from app.api.main import app
from app.api.routes import get_db, get_storage
from app.config.settings import Settings, get_settings
from app.rag.providers import web_fetch
from app.rag.providers.web_fetch import LinkError, fetch_link
from app.rag.storage.document_storage import LocalStorage

PUBLIC = "93.184.216.34"


@pytest.fixture
def anyio_backend() -> str:
    """Run the async tests on asyncio only."""
    return "asyncio"


@pytest.fixture(autouse=True)
def example_is_public(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve example.com to a public address without DNS; real lookups for IP literals."""
    real = web_fetch._public_address

    async def resolve(host: str) -> str:
        return PUBLIC if host == "example.com" else await real(host)

    monkeypatch.setattr(web_fetch, "_public_address", resolve)


def settings(**changes: object) -> Settings:
    """Return the settings with the given changes."""
    return get_settings().model_copy(update=changes)


def serving(handler) -> httpx.MockTransport:  # type: ignore[no-untyped-def]
    """A fake web server answering every request with the handler."""
    return httpx.MockTransport(handler)


@pytest.mark.anyio
async def test_links_to_internal_or_odd_addresses_are_refused() -> None:
    """Only plain public http(s) links work: no files, passwords, odd ports, or internal hosts."""
    refused = [
        "file:///etc/passwd", "ftp://example.com/a.pdf", "https://user:pw@example.com/a.pdf",
        "http://example.com:8080/a.pdf", "http://127.0.0.1/a.pdf", "http://localhost/a.pdf",
        "http://169.254.169.254/latest/meta-data", "http://[::1]/a.pdf", "http://10.0.0.5/a.pdf",
        "not a link",
    ]
    reached: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reached.append(request)
        return httpx.Response(200, content=b"%PDF-1")

    for link in refused:
        with pytest.raises(LinkError):
            await fetch_link(link, settings(), serving(handler))
    assert reached == []


@pytest.mark.anyio
async def test_download_connects_to_the_checked_address_and_names_the_file() -> None:
    """The request goes to the checked IP with the host name kept for Host and certificate."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"%PDF-1", headers={"content-type": "application/pdf"})

    name, data = await fetch_link(
        "https://example.com/papers/report%20one.pdf", settings(), serving(handler)
    )
    assert (name, data) == ("report one.pdf", b"%PDF-1")
    assert seen[0].url.host == PUBLIC and seen[0].headers["host"] == "example.com"
    assert seen[0].extensions["sni_hostname"] == "example.com"


@pytest.mark.anyio
async def test_an_address_without_a_file_name_takes_its_suffix_from_the_content_type() -> None:
    """A page address gets .html; Content-Disposition names the file when it is sent."""
    page = serving(lambda request: httpx.Response(200, content=b"<p>x</p>", headers={
        "content-type": "text/html; charset=utf-8"}))
    assert (await fetch_link("https://example.com/", settings(), page))[0] == "example.com.html"
    named = serving(lambda request: httpx.Response(200, content=b"%PDF-1", headers={
        "content-disposition": 'attachment; filename="q3.pdf"'}))
    assert (await fetch_link("https://example.com/download?id=7", settings(), named))[0] == "q3.pdf"


@pytest.mark.anyio
async def test_redirects_are_checked_again_and_capped() -> None:
    """A redirect to an internal address is refused; a loop ends at the redirect limit."""
    to_internal = serving(lambda request: httpx.Response(302, headers={
        "location": "http://10.0.0.1/secret.pdf"}))
    with pytest.raises(LinkError, match="private or internal"):
        await fetch_link("https://example.com/a.pdf", settings(), to_internal)
    loop = serving(lambda request: httpx.Response(302, headers={
        "location": "https://example.com/again"}))
    with pytest.raises(LinkError, match="too many times"):
        await fetch_link("https://example.com/a.pdf", settings(), loop)


@pytest.mark.anyio
async def test_a_failed_status_or_an_oversized_file_is_refused() -> None:
    """A 404 and a body over MAX_UPLOAD_BYTES both give a clear reason."""
    with pytest.raises(LinkError, match="HTTP 404"):
        await fetch_link(
            "https://example.com/a.pdf", settings(), serving(lambda r: httpx.Response(404))
        )
    big = serving(lambda request: httpx.Response(200, content=b"x" * 2048))
    with pytest.raises(LinkError, match="larger than"):
        await fetch_link("https://example.com/a.pdf", settings(max_upload_bytes=1024), big)


def test_link_route_stores_the_download_and_reports_a_refused_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST .../uploads/link stores a good download and returns status failed for a bad link."""
    async def download(link: str, active: Settings) -> tuple[str, bytes]:
        if "internal" in link:
            raise LinkError("This link points to a private or internal address.")
        return "paper.pdf", b"%PDF-1.4 body"

    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )
    monkeypatch.setattr("app.api.upload_pipeline.fetch_link", download)
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    try:
        url = f"/collections/{uuid4()}/uploads/link"
        good = TestClient(app).post(url, json={"url": "https://example.com/paper.pdf"}).json()
        bad = TestClient(app).post(url, json={"url": "http://internal.example/x.pdf"}).json()
    finally:
        app.dependency_overrides.clear()
    assert good["status"] == "stored" and good["filename"] == "paper.pdf" and good["upload_id"]
    assert bad["status"] == "failed" and "internal" in bad["error"]
