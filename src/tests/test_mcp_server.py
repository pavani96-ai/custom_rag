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

from app.config.settings import Settings
from app.mcp.client import RagApiClient, build_http_client
from app.mcp.server import build_server, resolve_upload_path

JOB = str(uuid4())


COLLECTION = str(uuid4())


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


def test_api_error_detail_reaches_the_client() -> None:
    """An API 404 becomes a tool error that carries the API's detail."""
    result = _call(FakeApi({}), "get_job", {"collection_id": COLLECTION, "job_id": JOB})
    assert result.isError
    assert "Unknown collection." in result.content[0].text


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/hosts"])
def test_upload_path_must_stay_inside_upload_dir(tmp_path: Path, path: str) -> None:
    """Relative escapes and absolute paths outside the folder are refused."""
    root = tmp_path / "uploads"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("x")
    with pytest.raises(Exception, match="Only files inside"):
        resolve_upload_path(str(root), path)
