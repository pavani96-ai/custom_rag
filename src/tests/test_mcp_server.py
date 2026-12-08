"""MCP server tests: tools call the API through a mock transport, never real services."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult
from starlette.testclient import TestClient

from app.config.settings import Settings
from app.mcp.client import RagApiClient, build_http_client
from app.mcp.server import allowed_hosts, build_server, resolve_upload_path

COLLECTION = str(uuid4())
DOCUMENT = str(uuid4())
JOB = str(uuid4())
UPLOAD_ID = "a" * 64


class FakeApi:
    """Records requests and answers them like the RAG API."""

    def __init__(self, routes: dict[tuple[str, str], httpx.Response]) -> None:
        """Keep canned responses keyed by (method, path)."""
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Return the canned response for the request, or 404."""
        self.requests.append(request)
        default = httpx.Response(404, json={"detail": "Unknown collection."})
        return self.routes.get((request.method, request.url.path), default)


def _settings(**overrides: Any) -> Settings:
    """Return settings for tests; MCP fields a local .env may set are pinned, then overridden."""
    fields = {"mcp_api_url": "http://api.test", "mcp_api_token": "", "mcp_upload_dir": ""}
    return Settings(**(fields | overrides))


def _client(fake: FakeApi, settings: Settings) -> RagApiClient:
    """Return an API client whose HTTP calls go to the fake."""
    return RagApiClient(build_http_client(settings, httpx.MockTransport(fake)))


def _call(fake: FakeApi, tool: str, args: dict, **overrides: Any) -> CallToolResult:
    """Call one tool through an in-memory MCP session and return the result."""
    settings = _settings(**overrides)
    server = build_server(_client(fake, settings), settings)

    async def run() -> CallToolResult:
        """Open a session and call the tool."""
        async with create_connected_server_and_client_session(server) as session:
            return await session.call_tool(tool, args)

    return asyncio.run(run())


def _ingest_response() -> httpx.Response:
    """Return the API's reply to a one-document ingest."""
    item = {"document_id": DOCUMENT, "job_id": JOB, "filename": "a.pdf", "status": "queued"}
    return httpx.Response(202, json=[item])


def test_tools_are_listed_with_read_only_hints() -> None:
    """Read tools are marked read-only; ingest and reindex tools are not."""
    settings = _settings()
    server = build_server(_client(FakeApi({}), settings), settings)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    read = {"list_collections", "list_documents", "search", "ask", "get_job"}
    writes = {"ingest_file", "retry_document", "reingest_document"}
    assert set(tools) == read | writes
    assert all(tools[name].annotations.readOnlyHint for name in read)
    assert not any(tools[name].annotations.readOnlyHint for name in writes)
    assert tools["reingest_document"].annotations.destructiveHint


def test_ask_posts_question_and_returns_answer() -> None:
    """ask sends the question and history to /ask and returns its answer and route."""
    answer = {"answer": "42", "sources": [], "route": "sql"}
    path = f"/collections/{COLLECTION}/ask"
    fake = FakeApi({("POST", path): httpx.Response(200, json=answer)})
    history = [{"role": "user", "content": "Revenue by year?"}]
    args = {"collection_id": COLLECTION, "question": "And 2024?", "history": history}
    result = _call(fake, "ask", args)
    assert not result.isError
    assert result.structuredContent["answer"] == "42"
    sent = json.loads(fake.requests[0].content)
    assert sent == {"query": "And 2024?", "history": history}
    assert "include_sql" not in fake.requests[0].url.params


def test_search_sends_top_k_and_bearer_token() -> None:
    """search posts the query and top_k with the configured token."""
    passage = {
        "chunk_id": str(uuid4()), "document_id": DOCUMENT, "filename": "a.pdf", "page": 3,
        "text": "Dropout", "score": 0.9,
    }
    path = f"/collections/{COLLECTION}/search"
    fake = FakeApi({("POST", path): httpx.Response(200, json=[passage])})
    args = {"collection_id": COLLECTION, "query": "dropout", "top_k": 3}
    result = _call(fake, "search", args, mcp_api_token="token-1")
    assert result.structuredContent["result"][0]["page"] == 3
    assert json.loads(fake.requests[0].content) == {"query": "dropout", "top_k": 3}
    assert fake.requests[0].headers["Authorization"] == "Bearer token-1"


def test_no_token_sends_no_authorization_header() -> None:
    """Without MCP_API_TOKEN, requests carry no Authorization header (local dev user)."""
    fake = FakeApi({})
    _call(fake, "list_documents", {"collection_id": COLLECTION})
    assert "Authorization" not in fake.requests[0].headers


def test_list_collections_uses_configured_workspace() -> None:
    """list_collections without an argument reads MCP_WORKSPACE_ID."""
    workspace = uuid4()
    row = {"id": COLLECTION, "workspace_id": str(workspace), "title": "Reports"}
    path = f"/workspaces/{workspace}/collections"
    fake = FakeApi({("GET", path): httpx.Response(200, json=[row])})
    result = _call(fake, "list_collections", {}, mcp_workspace_id=workspace)
    assert result.structuredContent["result"][0]["title"] == "Reports"


def test_api_error_detail_reaches_the_client() -> None:
    """An API 404 becomes a tool error that carries the API's detail."""
    result = _call(FakeApi({}), "get_job", {"collection_id": COLLECTION, "job_id": JOB})
    assert result.isError
    assert "Unknown collection." in result.content[0].text


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(503, json={"detail": "The question router is busy."}),
         "The question router is busy."),
        (httpx.Response(422, json={"detail": [{"msg": "field required"}, {"msg": "too long"}]}),
         "field required; too long"),
        (httpx.Response(502, json=["not", "an", "object"]), "502 Bad Gateway"),
        (httpx.Response(502, text="<html>Bad gateway</html>"), "502 Bad Gateway"),
    ],
)
def test_any_error_body_becomes_a_readable_tool_error(
    response: httpx.Response, expected: str,
) -> None:
    """A router 503, a validation list, a JSON list, or an HTML page each give a clear message."""
    fake = FakeApi({("GET", f"/collections/{COLLECTION}/jobs/{JOB}"): response})
    result = _call(fake, "get_job", {"collection_id": COLLECTION, "job_id": JOB})
    assert result.isError
    assert expected in result.content[0].text


def test_allowed_hosts_are_read_from_a_comma_list() -> None:
    """MCP_ALLOWED_HOSTS is split on commas, with blanks and spaces dropped."""
    settings = _settings(mcp_allowed_hosts=" mcp:8765, ,127.0.0.1:8765 ")
    assert allowed_hosts(settings) == ["mcp:8765", "127.0.0.1:8765"]


def _http_initialize(host: str) -> int:
    """POST an MCP initialize to the HTTP app with the given Host header; return the status."""
    settings = _settings(mcp_allowed_hosts="mcp:8765")
    app = build_server(_client(FakeApi({}), settings), settings).streamable_http_app()
    message = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "querymesh", "version": "1"}},
    }
    headers = {"host": host, "accept": "application/json, text/event-stream"}
    with TestClient(app, base_url=f"http://{host}") as http:
        return http.post("/mcp", json=message, headers=headers).status_code


def test_http_server_answers_an_allowed_host() -> None:
    """Over streamable HTTP, an agent on the rag-mcp network (Host mcp:8765) can initialize."""
    assert _http_initialize("mcp:8765") == 200


def test_http_server_refuses_another_host() -> None:
    """A Host outside MCP_ALLOWED_HOSTS is refused (DNS rebinding protection)."""
    assert _http_initialize("evil.example:8765") == 421


def test_ingest_file_uploads_then_queues(tmp_path: Path) -> None:
    """ingest_file stores the file and then queues the returned upload for indexing."""
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    stored = {"filename": "a.pdf", "status": "stored", "upload_id": UPLOAD_ID}
    fake = FakeApi(
        {
            ("POST", f"/collections/{COLLECTION}/uploads"): httpx.Response(200, json=[stored]),
            ("POST", f"/collections/{COLLECTION}/documents/ingest"): _ingest_response(),
        }
    )
    args = {"collection_id": COLLECTION, "path": "a.pdf"}
    result = _call(fake, "ingest_file", args, mcp_upload_dir=str(tmp_path))
    assert result.structuredContent["job_id"] == JOB
    assert b"%PDF-1.4" in fake.requests[0].content
    queued = json.loads(fake.requests[1].content)
    assert queued == {"documents": [{"upload_id": UPLOAD_ID, "filename": "a.pdf"}]}


def test_ingest_file_reports_failed_upload(tmp_path: Path) -> None:
    """A failed upload is reported and nothing is queued."""
    (tmp_path / "a.exe").write_bytes(b"MZ")
    failed = {"filename": "a.exe", "status": "failed", "error": "Unsupported file type."}
    path = f"/collections/{COLLECTION}/uploads"
    fake = FakeApi({("POST", path): httpx.Response(200, json=[failed])})
    args = {"collection_id": COLLECTION, "path": "a.exe"}
    result = _call(fake, "ingest_file", args, mcp_upload_dir=str(tmp_path))
    assert result.isError and "Unsupported file type." in result.content[0].text
    assert len(fake.requests) == 1


def test_ingest_file_is_disabled_without_upload_dir() -> None:
    """With MCP_UPLOAD_DIR empty, ingest_file refuses and calls nothing."""
    fake = FakeApi({})
    result = _call(fake, "ingest_file", {"collection_id": COLLECTION, "path": "/etc/hosts"})
    assert result.isError and "MCP_UPLOAD_DIR" in result.content[0].text
    assert fake.requests == []


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/hosts"])
def test_upload_path_must_stay_inside_upload_dir(tmp_path: Path, path: str) -> None:
    """Relative escapes and absolute paths outside the folder are refused."""
    root = tmp_path / "uploads"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("x")
    with pytest.raises(Exception, match="Only files inside"):
        resolve_upload_path(str(root), path)


def test_reingest_and_retry_call_their_routes() -> None:
    """reingest_document and retry_document post to their own routes."""
    one = {"document_id": DOCUMENT, "job_id": JOB, "filename": "a.pdf", "status": "queued"}
    base = f"/collections/{COLLECTION}/documents/{DOCUMENT}"
    fake = FakeApi(
        {
            ("POST", f"{base}/reingest"): httpx.Response(202, json=one),
            ("POST", f"{base}/retry"): httpx.Response(202, json=one),
        }
    )
    args = {"collection_id": COLLECTION, "document_id": DOCUMENT}
    assert not _call(fake, "reingest_document", args).isError
    assert not _call(fake, "retry_document", args).isError
    assert [r.url.path for r in fake.requests] == [f"{base}/reingest", f"{base}/retry"]
