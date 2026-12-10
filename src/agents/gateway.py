"""The QueryMesh gateway: the web app's Research mode calls `POST /query/stream`.

Design: docs/design-research-ui.md. The answer is streamed as server-sent events in the framing
of RAG chat: `status` (a finished step and the next one), then `done` (the cited answer), or
`error`.
Passage and answer text goes out as data; the browser renders it as text.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from agents.discover import build_discovery
from agents.graph import MeshGraph
from agents.llm.client import ModelOutputError
from agents.llm.factory import build_models
from agents.research import (
    ResearchDone,
    ResearchStatus,
    build_research_graph,
    stream_research,
)
from agents.retrieval.client import RagError
from agents.retrieval.factory import build_rag_client
from app.config.settings import Settings, get_settings
from app.observability.logs import configure_logging
from app.observability.tracing import configure_tracing

logger = structlog.get_logger(__name__)

RUN_FAILED = "The research run could not be completed."
CORS_METHODS = ["POST"]
CORS_HEADERS = ["content-type"]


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
    }


async def query_events(
    graph: MeshGraph, body: QueryRequest, settings: Settings
) -> AsyncIterator[str]:
    """Run the question and yield its events; a failure becomes one `error` event."""
    try:
        async for event in stream_research(graph, body.query, body.collection_id, settings):
            if isinstance(event, ResearchStatus):
                yield sse_frame("status", status_payload(event))
            else:
                yield sse_frame("done", done_payload(event))
    except (RagError, ModelOutputError) as exc:
        logger.error("research_failed", error=type(exc).__name__)
        yield sse_frame("error", {"detail": str(exc)})
    except Exception as exc:  # the boundary: never send internals to the browser
        logger.error("research_failed", error=type(exc).__name__)
        yield sse_frame("error", {"detail": RUN_FAILED})


def create_app(settings: Settings, graph: MeshGraph | None = None) -> FastAPI:
    """Build the gateway. Without a graph it builds one over the configured RAG and Gemini."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the research graph at start-up (unless one was given); close the RAG client."""
        if graph is not None:
            yield
            return
        rag = build_rag_client(settings)
        discovery = build_discovery(settings)
        try:
            app.state.graph = build_research_graph(
                rag, settings, build_models(settings), discovery
            )
            yield
        finally:
            await rag.aclose()
            if discovery is not None:
                await discovery.aclose()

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

    @app.post("/query/stream")
    async def query_stream(body: QueryRequest) -> StreamingResponse:
        """Stream one research run as server-sent events."""
        events = query_events(app.state.graph, body, settings)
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
