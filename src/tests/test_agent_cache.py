"""Tests for the gateway's answer cache: the key, what is stored, hits, and Redis failures."""

import json
from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID, passage_json
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from redis.exceptions import ConnectionError as RedisConnectionError
from test_agent_gateway import parse_events
from test_agent_research import ScriptedLlm, grade, models, rag_with

from agents.cache import answer_cache
from agents.exceptions import RagError
from agents.interfaces.gateway import create_app
from agents.llm.prompts import NOT_ANSWERABLE
from agents.llm.schemas import DraftAnswer
from agents.retrieval.factory import build_rag_client
from agents.retrieval.models import DocumentOut, Passage
from agents.supervisor.graph import citation
from agents.supervisor.research import build_research_graph
from agents.supervisor.schemas import ResearchDone
from agents.supervisor.state import CitedAnswer
from app.config.settings import Settings

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)
OTHER = UUID("00000000-0000-4000-8000-0000000000aa")
PASSAGE = Passage.model_validate(passage_json(1, "Text 1."))


class FakeStore:
    """A Redis stand-in: a dict that records each expiry, and can fail like a down server."""

    def __init__(self, down: bool = False) -> None:
        """Start empty; `down` makes every call raise a connection error."""
        self.data: dict[str, str] = {}
        self.expiries: list[int] = []
        self.down = down

    async def get(self, key: str) -> str | None:
        """Return the stored text, or None."""
        if self.down:
            raise RedisConnectionError("redis is down")
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int) -> object:
        """Store the text and note the expiry."""
        if self.down:
            raise RedisConnectionError("redis is down")
        self.data[key] = value
        self.expiries.append(ex)
        return True

    async def aclose(self) -> None:
        """Close nothing."""


def document(n: int, status: str = "ready", day: int = 1) -> DocumentOut:
    """Return document n, last changed on the given day of December."""
    return DocumentOut.model_validate({
        "document_id": f"00000000-0000-4000-8000-{n:012d}", "filename": f"doc{n}.pdf",
        "status": status, "updated_at": datetime(2026, 12, day, tzinfo=UTC).isoformat(),
    })


class Library:
    """The documents the fake RAG lists; a test changes them to change the corpus version."""

    def __init__(self, documents: list[DocumentOut], error: RagError | None = None) -> None:
        """Keep the documents, and an error to raise instead (no access)."""
        self.documents = documents
        self.error = error
        self.calls = 0

    async def __call__(self, collection_id: UUID) -> list[DocumentOut]:
        """List the documents, or raise the error."""
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.documents


def cited(text: str = "Y [1].", pending: list[str] | None = None,
          limited_by: str | None = None) -> CitedAnswer:
    """Return an answer that cites passage 1 (or nothing, when the text has no marker)."""
    passage = PASSAGE
    return CitedAnswer(
        text=text, citations=[citation(1, passage)] if "[1]" in text else [],
        limited_by=limited_by, pending_papers=pending or [],
    )


def make_cache(
    settings: Settings, store: FakeStore, library: Library
) -> answer_cache.AnswerCache:
    """Return the cache over the fake store and library."""
    return answer_cache.AnswerCache(store, library, settings)


async def question(
    cache: answer_cache.AnswerCache | None, settings: Settings, grader: ScriptedLlm,
    writer: ScriptedLlm, seen: list[httpx.Request], text: str = "What is CRAG?",
) -> ResearchDone:
    """Run one question through `stream_cached` over the mock RAG; return the final event."""
    rag = build_rag_client(settings, transport=rag_with([[1, 2, 3]], seen))
    graph = build_research_graph(rag, settings, models(grader, writer))
    done = None
    async for event in answer_cache.stream_cached(cache, graph, text, COLLECTION, settings):
        if isinstance(event, ResearchDone):
            done = event
    assert done is not None
    return done


def scripts() -> tuple[ScriptedLlm, ScriptedLlm]:
    """A grader that keeps passage 2 and a writer that cites it."""
    return ScriptedLlm(grade(2, 3)), ScriptedLlm(DraftAnswer(answerable=True, text="Y [2]."))


async def test_the_key_ignores_spacing_and_case_but_not_the_corpus_or_the_collection(
    agent_settings: Settings,
) -> None:
    """Same words give one key; another collection, or a changed or new document, another."""
    library = Library([document(1), document(2)])
    cache = make_cache(agent_settings, FakeStore(), library)
    first = await cache.key("What is CRAG?", COLLECTION)
    second = await cache.key("  what IS   crag? ", COLLECTION)
    library.documents = [document(1), document(2, day=2)]
    changed = await cache.key("What is CRAG?", COLLECTION)
    library.documents = [document(1), document(2, day=2), document(3, status="failed")]
    with_failed = await cache.key("What is CRAG?", COLLECTION)
    other = await cache.key("What is CRAG?", OTHER)

    assert first == second and first.startswith("qm:answer:")
    assert changed != first and other != first
    assert with_failed == changed  # a document that is not ready is not searchable
    assert other != with_failed  # same documents, another collection
    assert answer_cache.normalize_question(" A  b\nC ") == "a b c"


def test_only_a_cited_unlimited_answer_with_nothing_pending_is_cacheable() -> None:
    """A refusal, a capped answer, a pending paper, and an answer with no citation are not."""
    assert answer_cache.cacheable(cited())
    assert not answer_cache.cacheable(cited(pending=["A Paper"]))
    assert not answer_cache.cacheable(cited(limited_by="rewrites"))
    assert not answer_cache.cacheable(cited(text="No marker here."))
    assert not answer_cache.cacheable(cited(text=f"{NOT_ANSWERABLE} [1]"))


async def test_a_repeated_question_is_a_hit_that_makes_no_search_and_no_model_call(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    """The first run is stored with the TTL; the second returns it with zero calls, cache.hit."""
    store, library = FakeStore(), Library([document(1)])
    cache = make_cache(agent_settings, store, library)
    seen: list[httpx.Request] = []
    grader, writer = scripts()
    first = await question(cache, agent_settings, grader, writer, seen)
    assert first.answer.citations and store.expiries == [agent_settings.agent_cache_ttl_seconds]

    seen.clear()
    grader2, writer2 = scripts()
    second = await question(cache, agent_settings, grader2, writer2, seen, "what is  CRAG?")
    assert second.answer == first.answer and second.relevant[0].text == "Text 3."
    assert seen == [] and grader2.prompts == [] and writer2.prompts == []
    hits = [s.attributes.get("cache.hit") for s in spans.get_finished_spans()
            if s.name == "agent.cache"]
    assert hits == [False, True]


async def test_a_run_with_pending_papers_or_a_refusal_is_not_stored(
    agent_settings: Settings,
) -> None:
    """The answer of a run that queued papers is not stored, nor is a "not answerable" one."""
    store = FakeStore()
    cache = make_cache(agent_settings, store, Library([document(1)]))
    refusing = ScriptedLlm(DraftAnswer(answerable=False, text=""))
    await question(cache, agent_settings, ScriptedLlm(grade(2, 3)), refusing, [])
    assert store.data == {}

    done = ResearchDone("t", cited(pending=["A Paper"]), [PASSAGE])
    key = await cache.key("q", COLLECTION)
    assert await cache.put(key, done) is False and store.data == {}


async def test_redis_down_still_answers_and_unreadable_content_is_a_miss(
    agent_settings: Settings,
) -> None:
    """A dead Redis never fails the question; a stored value that is not a run is ignored."""
    down = make_cache(agent_settings, FakeStore(down=True), Library([document(1)]))
    grader, writer = scripts()
    done = await question(down, agent_settings, grader, writer, [])
    assert done.answer.citations and len(grader.prompts) == 1

    store = FakeStore()
    cache = make_cache(agent_settings, store, Library([document(1)]))
    store.data[await cache.key("What is CRAG?", COLLECTION)] = "not json"
    grader, writer = scripts()
    assert (await question(cache, agent_settings, grader, writer, [])).answer.citations
    assert len(grader.prompts) == 1


async def test_a_hit_never_skips_the_rags_access_check(agent_settings: Settings) -> None:
    """The documents call goes to the RAG first; its 403 ends the request, stored answer or not."""
    store = FakeStore()
    allowed = make_cache(agent_settings, store, Library([document(1)]))
    await question(allowed, agent_settings, *scripts(), [])
    assert store.data

    denied = make_cache(agent_settings, store, Library([], error=RagError("no access", 403)))
    with pytest.raises(RagError):
        await question(denied, agent_settings, *scripts(), [])


async def test_the_gateway_answers_a_repeat_from_the_cache(agent_settings: Settings) -> None:
    """The second POST of the same question returns the same `done` with the cited text."""
    store = FakeStore()
    cache = make_cache(agent_settings, store, Library([document(1)]))
    seen: list[httpx.Request] = []
    rag = build_rag_client(agent_settings, transport=rag_with([[1, 2, 3]], seen))
    grader, writer = scripts()
    graph = build_research_graph(rag, agent_settings, models(grader, writer))
    app = create_app(agent_settings, graph, cache)
    payload = {"query": "What is CRAG?", "collection_id": COLLECTION_ID}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as client:
        first = parse_events((await client.post("/query/stream", json=payload)).text)
        second = parse_events((await client.post("/query/stream", json=payload)).text)
    done_1, done_2 = first[-1], second[-1]
    assert [e for e, _ in second] == ["done"] and done_1[0] == "done"
    assert done_2[1]["answer"] == done_1[1]["answer"]
    assert done_2[1]["citations"] == done_1[1]["citations"] and done_2[1]["citations"][0]["text"]
    assert len(seen) == 1 and len(writer.prompts) == 1
    assert json.loads(json.dumps(done_2[1]))["pending_papers"] == []
