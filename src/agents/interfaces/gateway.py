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
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agents.cache.answer_cache import AnswerCache, DocumentLister, build_answer_cache, stream_cached
from agents.exceptions import ModelOutputError, RagError
from agents.interfaces.schemas import QueryRequest
from agents.llm import prompts
from agents.retrieval.auth import bearer_token, user_token_scope
from agents.retrieval.models import DocumentOut
from agents.supervisor import checkpoints
from agents.supervisor.graph import MeshGraph
from agents.supervisor.research import build_supervisor_graph, resolve_conversation
from agents.supervisor.schemas import ResearchDone, ResearchStatus
from agents.workers import contracts
from agents.workers.runtime import Caller
from agents.workers.wiring import build_mesh
from app.config.settings import Settings, get_settings
from app.observability import tracing
from app.observability.logs import get_logger, start_log_context
from app.observability.metrics import install_usage_logging, record_agent_failure, setup_metrics
from app.utils.pii import mask_pii

logger = get_logger(__name__)

UserResolver = Callable[[], Awaitable[UUID]]
CollectionCheck = Callable[[UUID], Awaitable[bool]]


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
        raise HTTPException(status_code=401, detail=prompts.SIGN_IN_REQUIRED)
    return token


def error_payload(exc: RagError | ModelOutputError) -> dict[str, Any]:
    """Return the `error` event's data; a RAG 401 or 403 gets a fixed text and its status."""
    status = exc.status_code if isinstance(exc, RagError) else None
    if status in prompts.REFUSED_STATUSES:
        return {"detail": prompts.REFUSED_STATUSES[status], "status": status}
    return {"detail": str(exc)}


async def research_frames(
    graph: MeshGraph, body: QueryRequest, settings: Settings, cache: AnswerCache | None = None,
    resolver: UserResolver | None = None,
) -> AsyncIterator[str]:
    """Run the question (or take its cached answer) and yield its `status` frames, then `done`.

    Personal data in the question is masked first (`MASK_PII`). The caller is whoever the
    RAG says the token belongs to (`resolver`; none in the CLI and tests). Their user ID owns the
    conversation and is bound to every log line of the run; a conversation ID that belongs to
    someone else is not used: the question starts a new one.
    The run is one Langfuse trace: the question in, the answer out, an error marking it ERROR.
    The identity check is a step of that trace, and the user joins it once known.
    The `done` frame carries the `conversation_id` to send with the next question.
    """
    query, found = mask_pii(body.query) if settings.mask_pii else (body.query, {})
    if found:
        logger.info("pii_masked", kinds=sorted(found), count=sum(found.values()))
    metadata = {"collection_id": str(body.collection_id)}
    with tracing.job_trace("research", {"question": query}, metadata=metadata) as step:
        owner = str(await resolver()) if resolver is not None else None
        conversation_id = await resolve_conversation(graph, body.conversation_id, owner)
        details = {"conversation_id": str(conversation_id)}
        if owner is not None:
            start_log_context(user_id=owner, conversation_id=str(conversation_id))
            details["user_id"] = owner
        with tracing.trace_details(details, user_id=owner):
            events = stream_cached(
                cache, graph, query, body.collection_id, settings, conversation_id, owner
            )
            async for event in events:
                if isinstance(event, ResearchStatus):
                    yield sse_frame("status", status_payload(event))
                else:
                    answer = event.answer
                    step.finish({"answer": answer.text, "limited_by": answer.limited_by})
                    payload = {**done_payload(event), "conversation_id": str(conversation_id)}
                    yield sse_frame("done", payload)


async def query_events(
    graph: MeshGraph, body: QueryRequest, settings: Settings, token: str | None = None,
    cache: AnswerCache | None = None, resolver: UserResolver | None = None,
    research_check: CollectionCheck | None = None,
) -> AsyncIterator[str]:
    """Run the question as the token's user and yield its events; a failure is one `error` event.

    A collection that is not a research collection gets one `error` event and nothing runs: Query
    Mesh adds arXiv papers to the collection it answers over (`research_check`; none in tests).
    """
    try:
        with user_token_scope(token):
            if research_check is not None and not await research_check(body.collection_id):
                logger.info("collection_not_research")
                yield sse_frame("error", {"detail": prompts.NOT_A_RESEARCH_COLLECTION})
                return
            async for frame in research_frames(graph, body, settings, cache, resolver):
                yield frame
    except (RagError, ModelOutputError) as exc:
        logger.error("research_failed", error=type(exc).__name__)
        record_agent_failure()
        yield sse_frame("error", error_payload(exc))
    except Exception as exc:  # the boundary: never send internals to the browser
        logger.error("research_failed", error=type(exc).__name__)
        record_agent_failure()
        yield sse_frame("error", {"detail": prompts.RUN_FAILED})


def user_resolver(mesh: Caller, settings: Settings) -> UserResolver:
    """Return the function that asks the retrieval worker who the signed-in caller is.

    The RAG verifies the token to answer, so a bad token is refused here, before any model call.
    """

    async def who_am_i() -> UUID:
        """Return the user ID the RAG verified for this request's token."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        report = await mesh.call(contracts.WHO_AM_I, contracts.WhoTask(budget=budget))
        if report.user_id is None:
            raise RagError("RAG me returned no user")
        return report.user_id

    return who_am_i


def collection_checker(mesh: Caller, settings: Settings) -> CollectionCheck:
    """Return the function that asks the RAG whether a collection is a research collection."""

    async def is_research(collection_id: UUID) -> bool:
        """Return the collection's research flag, read as the signed-in caller."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        task = contracts.CollectionTask(budget=budget, collection_id=collection_id)
        report = await mesh.call(contracts.GET_COLLECTION, task)
        return report.research

    return is_research


def document_lister(mesh: Caller, settings: Settings) -> DocumentLister:
    """Return the function that lists a collection's documents through the retrieval worker."""

    async def list_documents(collection_id: UUID) -> list[DocumentOut]:
        """List the documents as the signed-in caller (the RAG checks access)."""
        budget = contracts.Budget(tool_calls_left=1, cost_left_usd=settings.agent_max_cost_usd)
        task = contracts.ListTask(budget=budget, collection_id=collection_id)
        report = await mesh.call(contracts.LIST_PAPERS, task)
        return report.documents

    return list_documents


async def open_saver(stack: AsyncExitStack, settings: Settings) -> AsyncPostgresSaver | None:
    """Open the run-state checkpointer on `stack`; None when it is off or PostgreSQL is down.

    A checkpoint is a record of a run, so a database that is down at start-up is logged and the
    gateway runs without one (as it runs uncached when Redis is down).
    """
    if not settings.agent_checkpoints:
        return None
    try:
        return await stack.enter_async_context(checkpoints.open_checkpointer(settings))
    except psycopg.Error as exc:
        logger.error("checkpointer_unavailable", error_type=type(exc).__name__)
        return None


def create_app(
    settings: Settings, graph: MeshGraph | None = None, cache: AnswerCache | None = None,
    resolver: UserResolver | None = None, research_check: CollectionCheck | None = None,
) -> FastAPI:
    """Build the gateway. Without a graph it builds one over the configured RAG and Gemini.

    The answer cache is the one given, or (when the gateway builds its own graph) the Redis
    cache unless AGENT_CACHE_TTL_SECONDS is 0. The user resolver is the one given, or (with its
    own graph) the retrieval worker's `who_am_i`. The research check is the one given, or the
    retrieval worker's `get_collection`.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the supervisor at start-up (unless a graph was given); close its clients."""
        if graph is not None:
            yield
            return
        setup = build_mesh(settings)
        app.state.cache = build_answer_cache(settings, document_lister(setup.mesh, settings))
        app.state.resolver = user_resolver(setup.mesh, settings)
        app.state.research_check = collection_checker(setup.mesh, settings)
        try:
            async with AsyncExitStack() as stack:
                saver = await open_saver(stack, settings)
                app.state.graph = build_supervisor_graph(
                    setup.mesh, settings, setup.can_discover, checkpointer=saver
                )
                yield
        finally:
            if app.state.cache is not None:
                await app.state.cache.aclose()
            await setup.aclose()
            tracing.shutdown_langfuse()

    app = FastAPI(title="QueryMesh gateway", lifespan=lifespan)
    app.state.graph = graph
    app.state.cache = cache
    app.state.resolver = resolver
    app.state.research_check = research_check
    origins = [item.strip() for item in settings.web_origins.split(",") if item.strip()]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=prompts.CORS_METHODS,
        allow_headers=prompts.CORS_HEADERS,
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
        events = query_events(
            app.state.graph, body, settings, token, app.state.cache, app.state.resolver,
            app.state.research_check,
        )
        return StreamingResponse(
            events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app


def create_default_app() -> FastAPI:
    """Build the gateway from the environment (uvicorn's app factory)."""
    settings = get_settings()
    tracing.configure_tracing("agents-gateway")
    tracing.configure_langfuse(settings)
    setup_metrics("agents-gateway")
    install_usage_logging()
    return create_app(settings)
