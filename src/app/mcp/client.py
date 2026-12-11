"""HTTP client for the RAG API, used by the MCP server.

Every call goes through the API, so sign-in, per-collection authorization, leases, caches,
guardrails and llm_usage logging apply exactly as they do for the web app. Responses are
validated with the API's own models from app.schema.models.
"""

from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from pydantic import TypeAdapter

from app.config.settings import Settings
from app.schema import models


class RagApiError(Exception):
    """The API refused a request or could not be reached; the message is safe to show."""


def build_http_client(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    """Return an httpx client for the API with the bearer token, when one is set.

    transport replaces the network layer; tests pass an httpx.MockTransport.
    """
    headers = {}
    token = settings.mcp_api_token.get_secret_value()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(
        base_url=settings.mcp_api_url, headers=headers, timeout=settings.mcp_timeout_seconds,
        transport=transport,
    )


def _error_detail(response: httpx.Response) -> str:
    """Return the API's error detail, or the status line when the body has none.

    A proxy or gateway may answer with HTML or a JSON list, so only a JSON object's detail is
    read; FastAPI's validation errors (a list of {"msg": ...}) become their joined messages.
    """
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) for item in detail if item)
    if detail:
        return str(detail)
    return f"{response.status_code} {response.reason_phrase}"


class RagApiClient:
    """Typed wrapper over the API routes that the MCP tools expose."""

    def __init__(self, http: httpx.Client) -> None:
        """Keep the httpx client; tests pass one with a mock transport."""
        self._http = http

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send one request and return its JSON body, raising RagApiError on failure."""
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise RagApiError(f"RAG API unreachable at {self._http.base_url}: {exc}") from exc
        if response.is_error:
            raise RagApiError(f"RAG API error: {_error_detail(response)}")
        return response.json()

    def list_collections(self, workspace_id: UUID) -> list[models.CollectionOut]:
        """Return the workspace's collections, newest first."""
        body = self._request("GET", f"/workspaces/{workspace_id}/collections")
        return TypeAdapter(list[models.CollectionOut]).validate_python(body)

    def list_documents(self, collection_id: UUID) -> list[models.DocumentOut]:
        """Return the collection's documents with their indexing status."""
        body = self._request("GET", f"/collections/{collection_id}/documents")
        return TypeAdapter(list[models.DocumentOut]).validate_python(body)

    def search(self, collection_id: UUID, query: str, top_k: int) -> list[models.Passage]:
        """Return reranked passages for the query."""
        payload = {"query": query, "top_k": top_k}
        body = self._request("POST", f"/collections/{collection_id}/search", json=payload)
        return TypeAdapter(list[models.Passage]).validate_python(body)

    def ask(
        self, collection_id: UUID, question: str, history: list[models.HistoryMessage],
        show_sql: bool
    ) -> models.Answer:
        """Answer one question through the router (table, summary, multistep or documents)."""
        payload = {"query": question, "history": [m.model_dump() for m in history]}
        params = {"include_sql": "true"} if show_sql else {}
        path = f"/collections/{collection_id}/ask"
        return models.Answer.model_validate(
            self._request("POST", path, json=payload, params=params)
        )

    def get_job(self, collection_id: UUID, job_id: UUID) -> models.JobOut:
        """Return the status of one ingest job."""
        body = self._request("GET", f"/collections/{collection_id}/jobs/{job_id}")
        return models.JobOut.model_validate(body)

    def upload(self, collection_id: UUID, path: Path) -> models.UploadResult:
        """Store one local file as an original; nothing is indexed yet."""
        with path.open("rb") as handle:
            files = [("files", (path.name, handle))]
            body = self._request("POST", f"/collections/{collection_id}/uploads", files=files)
        return TypeAdapter(list[models.UploadResult]).validate_python(body)[0]

    def ingest(self, collection_id: UUID, upload: models.UploadResult) -> models.IngestOut:
        """Queue indexing for one stored upload."""
        item = {"upload_id": upload.upload_id, "filename": upload.filename}
        path = f"/collections/{collection_id}/documents/ingest"
        body = self._request("POST", path, json={"documents": [item]})
        return TypeAdapter(list[models.IngestOut]).validate_python(body)[0]

    def reindex(self, collection_id: UUID, document_id: UUID, replace: bool) -> models.IngestOut:
        """Queue a document again: retry a failed one, or reingest it from its original."""
        action = "reingest" if replace else "retry"
        path = f"/collections/{collection_id}/documents/{document_id}/{action}"
        return models.IngestOut.model_validate(self._request("POST", path))
