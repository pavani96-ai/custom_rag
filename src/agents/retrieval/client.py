"""Typed async client for the RAG HTTP API (docs/architecture.md, "QueryMesh agents").

Every call has a timeout (set on the httpx client by the factory), retries per
middleware.retry, sends X-Request-ID and traceparent, and validates the response before use.
RAG errors are raised as RagError with the RAG's own message, never replaced with a guess.
Logs carry the operation, status, and timings only: never questions, passages, or headers.
"""

import asyncio
import functools
import time
from typing import Any
from uuid import UUID

import httpx
from opentelemetry import propagate, trace
from pydantic import TypeAdapter, ValidationError

from agents.exceptions import RagError
from agents.middleware.retry import RetryPolicy, Sleep, send_with_retries
from agents.retrieval import models
from agents.retrieval.auth import TokenProvider
from app.observability.logs import get_logger
from app.observability.metrics import record_agent_http

# httpx multipart files: (form field, (filename, bytes, content type)).
UploadFiles = list[tuple[str, tuple[str, bytes, str]]]

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

PASSAGES = TypeAdapter(list[models.Passage])
DOCUMENTS = TypeAdapter(list[models.DocumentOut])
ANSWER = TypeAdapter(models.Answer)
ME = TypeAdapter(models.MeOut)
COLLECTION = TypeAdapter(models.CollectionOut)
UPLOADS = TypeAdapter(list[models.UploadResult])
INGESTED = TypeAdapter(list[models.IngestOut])
INGEST_ONE = TypeAdapter(models.IngestOut)
JOB = TypeAdapter(models.JobOut)


class RagClient:
    """The RAG routes QueryMesh uses: search, ask, documents, and PDF ingestion."""

    def __init__(
        self, http: httpx.AsyncClient, retry: RetryPolicy, tokens: TokenProvider,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        """Keep the transport pieces; the factory builds them, tests pass fakes."""
        self._http = http
        self._retry = retry
        self._tokens = tokens
        self._sleep = sleep

    async def me(self, request_id: str) -> UUID:
        """Return the caller's user ID; the RAG verifies the token to answer (401 if invalid)."""
        data = await self._call("me", "GET", "/me", request_id, idempotent=True)
        return _validate(ME, data, "me").user_id

    async def collection(self, collection_id: UUID, request_id: str) -> models.CollectionOut:
        """Return the collection, including whether it is a research collection."""
        path = f"/collections/{collection_id}"
        data = await self._call("collection", "GET", path, request_id, idempotent=True)
        return _validate(COLLECTION, data, "collection")

    async def search(
        self, collection_id: UUID, query: str, top_k: int, request_id: str,
        multihop: bool = False,
    ) -> list[models.Passage]:
        """Return reranked passages for the query (read-only, so timeouts are retried).

        multihop asks the RAG to check the first search and search for any fact it lacks.
        """
        body = models.SearchRequest(query=query, top_k=top_k, multihop=multihop).model_dump()
        path = f"/collections/{collection_id}/search"
        data = await self._call("search", "POST", path, request_id, idempotent=True, json=body)
        return _validate(PASSAGES, data, "search")

    async def ask(self, collection_id: UUID, question: str, request_id: str) -> models.Answer:
        """Return the RAG's routed, cited answer. A timeout is not retried: the RAG may answer."""
        body = models.AskRequest(query=question).model_dump()
        path = f"/collections/{collection_id}/ask"
        data = await self._call("ask", "POST", path, request_id, idempotent=False, json=body)
        return _validate(ANSWER, data, "ask")

    async def list_documents(
        self, collection_id: UUID, request_id: str
    ) -> list[models.DocumentOut]:
        """Return the collection's documents with their indexing status."""
        path = f"/collections/{collection_id}/documents"
        data = await self._call("documents", "GET", path, request_id, idempotent=True)
        return _validate(DOCUMENTS, data, "documents")

    async def upload_pdf(
        self, collection_id: UUID, filename: str, content: bytes, request_id: str
    ) -> str:
        """Store one PDF in the RAG and return its upload ID. Nothing is indexed yet.

        Upload IDs are the SHA256 of the bytes, so a retried upload stores nothing twice.
        """
        files: UploadFiles = [("files", (filename, content, "application/pdf"))]
        path = f"/collections/{collection_id}/uploads"
        data = await self._call("upload", "POST", path, request_id, idempotent=True, files=files)
        return _stored_upload_id(_validate(UPLOADS, data, "upload"))

    async def ingest(
        self, collection_id: UUID, upload_id: str, filename: str, request_id: str
    ) -> models.IngestOut:
        """Queue indexing of a stored upload and return the document and job IDs.

        The RAG answers a repeat of the same bytes with "duplicate" and the existing IDs,
        so a retried ingest queues nothing twice.
        """
        item = models.IngestItem(upload_id=upload_id, filename=filename)
        body = models.IngestRequest(documents=[item]).model_dump()
        path = f"/collections/{collection_id}/documents/ingest"
        data = await self._call("ingest", "POST", path, request_id, idempotent=True, json=body)
        return _single(_validate(INGESTED, data, "ingest"), "ingest")

    async def get_job(self, collection_id: UUID, job_id: UUID, request_id: str) -> models.JobOut:
        """Return the progress of one ingest job."""
        path = f"/collections/{collection_id}/jobs/{job_id}"
        data = await self._call("job", "GET", path, request_id, idempotent=True)
        return _validate(JOB, data, "job")

    async def reingest(
        self, collection_id: UUID, document_id: UUID, request_id: str
    ) -> models.IngestOut:
        """Index a stored document again from its original, with the RAG's current models.

        Not retried on timeout: a second request for a running document gets 409.
        """
        path = f"/collections/{collection_id}/documents/{document_id}/reingest"
        data = await self._call("reingest", "POST", path, request_id, idempotent=False)
        return _validate(INGEST_ONE, data, "reingest")

    async def aclose(self) -> None:
        """Close the HTTP connection pool."""
        await self._http.aclose()

    async def _call(
        self, operation: str, method: str, path: str, request_id: str, *, idempotent: bool,
        json: dict[str, Any] | None = None, files: UploadFiles | None = None,
    ) -> object:
        """Send one logical call inside a span and return its JSON body."""
        started = time.perf_counter()
        with tracer.start_as_current_span(f"rag.{operation}") as span:
            span.set_attribute("rag.operation", operation)
            span.set_attribute("rag.request_id", request_id)
            try:
                response = await self._send_with_retries(
                    operation, method, path, request_id, idempotent, json, files
                )
            except RagError:
                record_agent_http("rag", operation, None, (time.perf_counter() - started) * 1000)
                raise
            span.set_attribute("http.response.status_code", response.status_code)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        record_agent_http("rag", operation, response.status_code, duration_ms)
        logger.info(
            "rag_call", operation=operation, status=response.status_code, duration_ms=duration_ms
        )
        if response.is_error:
            raise RagError(
                f"RAG {operation} failed: {_error_detail(response)}", response.status_code
            )
        return _json_body(response, operation)

    async def _send_with_retries(
        self, operation: str, method: str, path: str, request_id: str, idempotent: bool,
        json: dict[str, Any] | None, files: UploadFiles | None,
    ) -> httpx.Response:
        """Send the request, retrying per the policy; return the last response."""
        send = functools.partial(self._send, method, path, request_id, json, files)
        try:
            return await send_with_retries(
                send,
                self._retry,
                self._sleep,
                idempotent=idempotent,
                service="rag",
                operation=operation,
            )
        except httpx.TransportError as error:
            raise RagError(_transport_message(operation, error)) from error

    async def _send(
        self, method: str, path: str, request_id: str, json: dict[str, Any] | None,
        files: UploadFiles | None,
    ) -> httpx.Response:
        """Send one HTTP request with the tracing and auth headers."""
        headers = await self._headers(request_id)
        return await self._http.request(method, path, json=json, files=files, headers=headers)

    async def _headers(self, request_id: str) -> dict[str, str]:
        """Return X-Request-ID, traceparent, and, in cloud mode, the bearer token."""
        headers = {"X-Request-ID": request_id}
        propagate.inject(headers)
        token = await self._tokens.token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers


def _validate[T](adapter: TypeAdapter[T], data: object, operation: str) -> T:
    """Validate a RAG body against its mirrored model, or raise RagError."""
    try:
        return adapter.validate_python(data)
    except ValidationError as exc:
        raise RagError(f"RAG {operation} returned an unexpected response shape") from exc


def _stored_upload_id(results: list[models.UploadResult]) -> str:
    """Return the upload ID of the one stored file, or raise RagError with the RAG's reason."""
    result = _single(results, "upload")
    if result.status != "stored" or not result.upload_id:
        raise RagError(f"RAG upload failed: {result.error or 'file was not stored'}")
    return result.upload_id


def _single[T](items: list[T], operation: str) -> T:
    """Return the only item of a one-file response, or raise RagError."""
    if len(items) != 1:
        raise RagError(f"RAG {operation} returned {len(items)} results for one file")
    return items[0]


def _json_body(response: httpx.Response, operation: str) -> object:
    """Return the response's JSON, or raise RagError when it is not JSON."""
    try:
        return response.json()
    except ValueError as exc:
        raise RagError(f"RAG {operation} returned a body that is not JSON") from exc


def _error_detail(response: httpx.Response) -> str:
    """Return the RAG's error detail, or the status line when the body has none."""
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) for item in detail if item)
    return str(detail) if detail else f"{response.status_code} {response.reason_phrase}"


def _transport_message(operation: str, error: httpx.TransportError) -> str:
    """Describe a transport failure without the request's content."""
    if isinstance(error, httpx.TimeoutException):
        return f"RAG {operation} timed out"
    return f"RAG {operation} unreachable ({type(error).__name__})"
