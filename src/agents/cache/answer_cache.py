"""Exact-match answer cache (docs/architecture.md, "Cache identity"): the same question over the
same documents gets the stored answer, with no search and no model call.

Key: `AGENT_CACHE_PREFIX` + `fingerprint_parts(normalized question, collection ID, corpus
version)`. The corpus version is a fingerprint of the collection's ready documents (ID and last
change), read through the RAG before every lookup. That one call does two jobs: the RAG checks
that the caller may read the collection (a cache hit never skips that check), and any upload,
re-index, or delete changes the key, whoever made it. Only a cited answer that no cap stopped
and that has no papers still pending is stored; a refusal, a limited answer, a screened
question, and an answer that a pending paper may change are never stored. Redis down, slow, or
holding something unreadable means a miss: the question is answered uncached, never failed.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol
from uuid import UUID, uuid4

from opentelemetry import trace
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from agents.cache.schemas import CachedRun
from agents.llm.prompts import NOT_ANSWERABLE
from agents.retrieval.models import DocumentOut
from agents.supervisor.graph import MeshGraph
from agents.supervisor.research import has_history, record_cached_turn, stream_research
from agents.supervisor.schemas import ResearchDone, ResearchEvent
from agents.supervisor.state import CitedAnswer
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_agent_cache
from app.observability.tracing import current_trace_id
from app.utils.fingerprint import fingerprint_parts

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

DocumentLister = Callable[[UUID], Awaitable[list[DocumentOut]]]


class KeyValueStore(Protocol):
    """The part of Redis the cache uses (a fake in tests)."""

    async def get(self, key: str) -> str | None:
        """Return the stored text, or None."""
        ...

    async def set(self, key: str, value: str, ex: int) -> object:
        """Store the text with an expiry in seconds."""
        ...

    async def aclose(self) -> None:
        """Close the connection."""
        ...


def normalize_question(question: str) -> str:
    """Trim, collapse runs of spaces, and lowercase, so trivial spelling differences match."""
    return " ".join(question.split()).lower()


def corpus_version(documents: list[DocumentOut]) -> str:
    """Return a fingerprint of the ready documents (ID and last change), in a fixed order."""
    ready = sorted(f"{d.document_id}@{d.updated_at.isoformat()}" for d in documents
                   if d.status == "ready")
    return fingerprint_parts(ready)


def cacheable(answer: CitedAnswer) -> bool:
    """True for a cited answer no cap stopped, with no paper pending and not a refusal."""
    return bool(
        answer.citations and answer.limited_by is None and not answer.pending_papers
        and not answer.text.startswith(NOT_ANSWERABLE)
    )


class AnswerCache:
    """Reads and writes cached runs; every Redis failure is a miss."""

    def __init__(
        self, store: KeyValueStore, documents: DocumentLister, settings: Settings
    ) -> None:
        """Keep the Redis store, the way to list a collection's documents, and the settings."""
        self._store = store
        self._documents = documents
        self._settings = settings

    async def key(self, question: str, collection_id: UUID) -> str:
        """Return the cache key; a RAG error (no access, no collection) is raised, as in a run."""
        version = corpus_version(await self._documents(collection_id))
        digest = fingerprint_parts([normalize_question(question), str(collection_id), version])
        return f"{self._settings.agent_cache_prefix}{digest}"

    async def get(self, key: str) -> CachedRun | None:
        """Return the stored run, or None on a miss, a Redis failure, or unreadable content."""
        try:
            raw = await self._store.get(key)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("agent_cache_unavailable", operation="get", error=type(exc).__name__)
            return None
        if raw is None:
            return None
        try:
            return CachedRun.model_validate_json(raw)
        except ValidationError:
            logger.warning("agent_cache_unreadable")
            return None

    async def put(self, key: str, done: ResearchDone) -> bool:
        """Store the run when it may be cached; return whether it was stored."""
        if not cacheable(done.answer):
            return False
        cited = {c.chunk_id for c in done.answer.citations}
        run = CachedRun(
            answer=done.answer, relevant=[p for p in done.relevant if p.chunk_id in cited]
        )
        try:
            await self._store.set(
                key, run.model_dump_json(), ex=self._settings.agent_cache_ttl_seconds
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("agent_cache_unavailable", operation="set", error=type(exc).__name__)
            return False
        return True

    async def aclose(self) -> None:
        """Close the Redis connection."""
        await self._store.aclose()


def build_answer_cache(settings: Settings, documents: DocumentLister) -> AnswerCache | None:
    """Return the cache over Redis, or None when AGENT_CACHE_TTL_SECONDS is 0."""
    if settings.agent_cache_ttl_seconds == 0:
        return None
    store = Redis.from_url(
        settings.redis_url, decode_responses=True,
        socket_timeout=settings.agent_cache_timeout_seconds,
        socket_connect_timeout=settings.agent_cache_timeout_seconds,
    )
    return AnswerCache(store, documents, settings)


async def stream_cached(
    cache: AnswerCache | None, graph: MeshGraph, question: str, collection_id: UUID,
    settings: Settings, conversation_id: UUID | None = None, owner: str | None = None,
) -> AsyncIterator[ResearchEvent]:
    """Yield the stored answer when there is one, else run the question and store its answer.

    A follow-up means what the conversation made of it, not what its words say, so a
    conversation with history is never served from the cache and never stored in it. A cached
    first turn is still added to the conversation, so the follow-up has something to follow.
    """
    if cache is None or await has_history(graph, conversation_id):
        async for event in stream_research(
            graph, question, collection_id, settings, conversation_id, owner
        ):
            yield event
        return
    with tracer.start_as_current_span("agent.cache") as span:
        key = await cache.key(question, collection_id)
        hit = await cache.get(key)
        span.set_attribute("cache.hit", hit is not None)
        record_agent_cache("miss" if hit is None else "hit")
        trace_id = current_trace_id() or uuid4().hex
    if hit is not None:
        logger.info("agent_cache", result="hit")
        await record_cached_turn(
            graph, conversation_id, collection_id, question, hit.answer, settings, owner
        )
        yield ResearchDone(trace_id, hit.answer, hit.relevant)
        return
    async for event in stream_research(
        graph, question, collection_id, settings, conversation_id, owner
    ):
        if isinstance(event, ResearchDone):
            stored = await cache.put(key, event)
            record_agent_cache("stored" if stored else "not_stored")
            logger.info("agent_cache", result="stored" if stored else "not_stored")
        yield event
