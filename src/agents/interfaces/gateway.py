"""The QueryMesh gateway: the web app's Research mode calls `POST /query/stream`.

Design: docs/design-research-ui.md. The answer is streamed as server-sent events in the framing
of RAG chat: `status` (a finished step and the next one), then `done` (the cited answer), or
`error`.
Passage and answer text goes out as data; the browser renders it as text.

Sign-in: in cloud mode, or with GATEWAY_REQUIRE_SIGN_IN, a request without a bearer token is
refused with 401 before any model call. A token is passed through to the RAG for that request
(`UserTokenFirst`), so the RAG verifies it and authorizes the collection for that user; a RAG
401 or 403 ends the run with an `error` event that carries the status.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from agents.llm.client import ModelOutputError
from agents.llm.prompts import ACCESS_DENIED, SIGN_IN_REJECTED, SIGN_IN_REQUIRED
from agents.retrieval.auth import bearer_token, user_token_scope
from agents.retrieval.client import RagError
from agents.supervisor.graph import MeshGraph
from agents.supervisor.research import (
    ResearchDone,
    ResearchStatus,
    build_supervisor_graph,
    stream_research,
)
from agents.workers.wiring import build_mesh
from app.config.settings import Settings, get_settings
from app.observability.logs import configure_logging
from app.observability.tracing import configure_tracing

logger = structlog.get_logger(__name__)

RUN_FAILED = "The research run could not be completed."
CORS_METHODS = ["POST"]
CORS_HEADERS = ["content-type", "authorization"]
REFUSED_STATUSES = {401: SIGN_IN_REJECTED, 403: ACCESS_DENIED}


class QueryRequest(BaseModel):
    """Body of POST /query/stream: one research question over one collection."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    collection_id: UUID


def sse_frame(event: str, data: dict[str, Any]) -> str:
    """Format one server-sent event with a JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def status_payload(status: ResearchStatus) -> dict[str, Any]:
    """Return the `status` event's data: the step, its text, the next step, and the counts."""
    return {
        "step": status.step, "text": status.text, "next": status.next,
        "found": status.found, "kept": status.kept,
    }


def done_payload(done: ResearchDone) -> dict[str, Any]:
    """Return the `done` event's data: the answer text and each citation with its passage text."""
    text_of = {passage.chunk_id: passage.text for passage in done.relevant}
    citations = [
        {
            "marker": item.marker, "chunk_id": str(item.chunk_id),
            "document_id": str(item.document_id), "filename": item.filename, "page": item.page,
            "text": text_of.get(item.chunk_id, ""),
        }
        for item in done.answer.citations
    ]
    return {
        "answer": done.answer.text, "citations": citations,
        "limited_by": done.answer.limited_by, "trace_id": done.trace_id,
        "pending_papers": done.answer.pending_papers,
    }


def sign_in_required(settings: Settings) -> bool:
    """True in cloud mode or when GATEWAY_REQUIRE_SIGN_IN is on: a request needs a token."""
    return settings.is_cloud or settings.gateway_require_sign_in


def request_token(authorization: str | None, settings: Settings) -> str | None:
    """Return the caller's bearer token, or raise 401 when sign-in is required and it is absent.

    The gateway does not verify the token: the RAG does, on the first call (the first graph step
    is a search, so no model call runs before that), and authorizes the collection for the user.
    """
    token = bearer_token(authorization)
    if token is None and sign_in_required(settings):
        raise HTTPException(status_code=401, detail=SIGN_IN_REQUIRED)
    return token


def error_payload(exc: RagError | ModelOutputError) -> dict[str, Any]:
    """Return the `error` event's data; a RAG 401 or 403 gets a fixed text and its status."""
    status = exc.status_code if isinstance(exc, RagError) else None
    if status in REFUSED_STATUSES:
        return {"detail": REFUSED_STATUSES[status], "status": status}
    return {"detail": str(exc)}


async def research_frames(
    graph: MeshGraph, body: QueryRequest, settings: Settings
) -> AsyncIterator[str]:
    """Run the question and yield its `status` frames, then its `done` frame."""
    async for event in stream_research(graph, body.query, body.collection_id, settings):
        if isinstance(event, ResearchStatus):
            yield sse_frame("status", status_payload(event))
        else:
            yield sse_frame("done", done_payload(event))


async def query_events(
    graph: MeshGraph, body: QueryRequest, settings: Settings, token: str | None = None
) -> AsyncIterator[str]:
    """Run the question as the token's user and yield its events; a failure is one `error` event."""
    try:
        with user_token_scope(token):
            async for frame in research_frames(graph, body, settings):
                yield frame
    except (RagError, ModelOutputError) as exc:
        logger.error("research_failed", error=type(exc).__name__)
        yield sse_frame("error", error_payload(exc))
    except Exception as exc:  # the boundary: never send internals to the browser
        logger.error("research_failed", error=type(exc).__name__)
        yield sse_frame("error", {"detail": RUN_FAILED})


def create_app(settings: Settings, graph: MeshGraph | None = None) -> FastAPI:
    """Build the gateway. Without a graph it builds one over the configured RAG and Gemini."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the supervisor at start-up (unless a graph was given); close its clients."""
        if graph is not None:
            yield
            return
        setup = build_mesh(settings)
        try:
            app.state.graph = build_supervisor_graph(setup.mesh, settings, setup.can_discover)
            yield
        finally:
            await setup.aclose()

    app = FastAPI(title="QueryMesh gateway", lifespan=lifespan)
    app.state.graph = graph
    origins = [item.strip() for item in settings.web_origins.split(",") if item.strip()]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=CORS_METHODS,
        allow_headers=CORS_HEADERS,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report that the gateway is up."""
        return {"status": "ok"}

    async def caller_token(authorization: str | None = Header(default=None)) -> str | None:
        """Return the caller's bearer token; 401 before anything runs when it is required."""
        return request_token(authorization, settings)

    @app.post("/query/stream")
    async def query_stream(
        body: QueryRequest, token: str | None = Depends(caller_token)
    ) -> StreamingResponse:
        """Stream one research run as server-sent events, calling the RAG as the caller."""
        events = query_events(app.state.graph, body, settings, token)
        return StreamingResponse(
            events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app


def create_default_app() -> FastAPI:
    """Build the gateway from the environment (uvicorn's app factory)."""
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_tracing("agents-gateway")
    return create_app(settings)
