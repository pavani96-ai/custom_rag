"""Tests for discovery in the research loop: the arXiv search, the discover step, its routing."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import httpx
import pytest
from agent_arxiv_fixtures import entry, feed
from agent_fixtures import COLLECTION_ID, passage_json
from test_agent_arxiv_client import FakeClock, client_for
from test_agent_ingestion import FakeArxiv, FakeRegistry, paper
from test_agent_rag_client import Recorder
from test_agent_research import ScriptedLlm, models

from agents.exceptions import ArxivError, BudgetExceededError
from agents.llm.schemas import ArxivQuery, DraftAnswer, GradeResult, PassageGrade, QueryRewrite
from agents.papers.arxiv.client import arxiv_search_query
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.discovery import Discovery
from agents.retrieval.factory import build_rag_client
from agents.retrieval.models import DocumentOut
from agents.supervisor.research import build_research_graph, route_after_grade, stream_research
from agents.supervisor.schemas import ResearchDone, ResearchStatus
from agents.workers.contracts import (
    FIND_PAPERS,
    LIST_PAPERS,
    Budget,
    FindReport,
    FindTask,
    ListReport,
    ListTask,
)
from agents.workers.runtime import BoundSkill, LocalMesh
from agents.workers.services.discovery import DiscoveryWorker
from agents.workers.services.ingestion import IngestionWorker
from app.config.settings import Settings

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)


class SearchArxiv(FakeArxiv):
    """An arXiv client whose search returns the given papers (or raises) and records the call."""

    def __init__(self, found: list[ArxivPaper], fails: bool = False) -> None:
        """Keep the papers to return."""
        super().__init__()
        self.found = found
        self.fails = fails
        self.searches: list[tuple[str, list[str], int]] = []
        self.since: list[datetime | None] = []
        self.lookups: list[tuple[str, int | None]] = []

    async def search_papers(
        self, keywords: str, categories: list[str], limit: int, since: datetime | None = None
    ) -> list[ArxivPaper]:
        """Record the search; return the papers, cut to the limit."""
        self.searches.append((keywords, categories, limit))
        self.since.append(since)
        if self.fails:
            raise ArxivError("arXiv is down")
        return self.found[:limit]

    async def get_paper(self, arxiv_id: str, version: int | None = None) -> ArxivPaper | None:
        """Record the lookup; return the first paper with that ID, or None."""
        self.lookups.append((arxiv_id, version))
        if self.fails:
            raise ArxivError("arXiv is down")
        return next((p for p in self.found if p.arxiv_id == arxiv_id), None)

    async def aclose(self) -> None:
        """Close nothing."""


def open_in(registry: FakeRegistry):
    """Return the function a Discovery calls to open its registry."""

    async def open_registry() -> FakeRegistry:
        """Hand out the shared fake registry."""
        return registry

    return open_registry


def test_the_search_query_keeps_only_plain_words_inside_the_categories() -> None:
    """Quotes, colons, and operators from model text are dropped; no word means no query."""
    query = arxiv_search_query('Self-RAG "reflection tokens" ; cat:cs.CR', ["cs.CL", "cs.IR"])
    assert query == (
        "(all:self-rag AND all:reflection AND all:tokens AND all:cat AND all:cs AND all:cr)"
        " AND (cat:cs.CL OR cat:cs.IR)"
    )
    assert arxiv_search_query(" !! ", ["cs.CL"]) is None


async def test_search_asks_for_the_best_matches_and_returns_the_papers() -> None:
    """One request sorted by relevance, sized to the limit, scoped to the category."""
    arxiv = Recorder(httpx.Response(200, content=feed(entry("2412.00001", 1, "2026-12-05"))))
    found = await client_for(arxiv, FakeClock()).search_papers("crag", ["cs.CL"], 3)

    params = arxiv.requests[0].url.params
    assert params["sortBy"] == "relevance" and params["max_results"] == "3"
    assert params["search_query"] == "(all:crag) AND (cat:cs.CL)"
    assert [p.versioned_id for p in found] == ["2412.00001v1"]


BUDGET = Budget(tool_calls_left=20, cost_left_usd=0.5)
LABEL = "A Paper (arXiv:2411.00002v1, https://arxiv.org/abs/2411.00002v1)"


def listing(document_ids: list[UUID]) -> list[BoundSkill]:
    """A retrieval worker that lists these documents for the collection."""

    async def list_papers(task: ListTask) -> ListReport:
        """Return one ready document per ID."""
        documents = [
            DocumentOut(
                document_id=document_id, filename=f"{document_id}.pdf", status="ready",
                updated_at=datetime(2026, 12, 11, tzinfo=UTC),
            )
            for document_id in document_ids
        ]
        return ListReport(documents=documents)

    return [BoundSkill(LIST_PAPERS, list_papers)]


async def find_papers(
    settings: Settings, arxiv: SearchArxiv, registry: FakeRegistry, keywords: str = "crag",
    document_ids: list[UUID] | None = None,
) -> FindReport:
    """Run the discovery worker, and the ingestion worker it delegates to, in one process."""
    mesh, discovery = LocalMesh(), Discovery(arxiv, open_in(registry))
    llm = ScriptedLlm(ArxivQuery(query=keywords))
    mesh.register(DiscoveryWorker(discovery, llm, settings, mesh).skills())
    mesh.register(IngestionWorker(discovery, settings, mesh).skills())
    mesh.register(listing(document_ids or []))
    task = FindTask(
        budget=BUDGET, collection_id=COLLECTION, question="What is CRAG?", missing="CRAG"
    )
    return await mesh.call(FIND_PAPERS, task)


async def test_discover_skips_held_papers_and_queues_only_the_cap(
    agent_settings: Settings,
) -> None:
    """Of three hits, the held one is skipped and only AGENT_MAX_NEW_PAPERS are queued."""
    settings = agent_settings.model_copy(update={"agent_max_new_papers": 1})
    hits = [paper("2411.00001"), paper("2411.00002"), paper("2411.00003")]
    arxiv, registry = SearchArxiv(hits), FakeRegistry({("2411.00001", 1)})
    report = await find_papers(settings, arxiv, registry)

    assert [p.arxiv_id for p in registry.queued] == ["2411.00002"]
    assert report.found == 3 and report.queued_papers == [LABEL] and registry.recorded == []
    assert arxiv.searches == [("crag", ["cs.CL"], settings.agent_discovery_candidates)]
    assert report.tool_calls_used == 3 and report.cost_usd == 0.01


async def test_discover_reconciles_the_registry_with_the_documents_the_rag_lists(
    agent_settings: Settings,
) -> None:
    """Before it decides what is held, discovery gives the registry the RAG's real document IDs."""
    ids = [uuid4(), uuid4()]
    registry = FakeRegistry(set())
    hits = SearchArxiv([paper("2411.00002")])
    await find_papers(agent_settings, hits, registry, document_ids=ids)
    assert registry.reconciled == [ids]


async def test_discover_queues_nothing_past_the_daily_limit(agent_settings: Settings) -> None:
    """Papers questions already queued today use up AGENT_MAX_QUEUED_PER_DAY."""
    settings = agent_settings.model_copy(update={"agent_max_queued_per_day": 3})
    hits = [paper("2411.00001"), paper("2411.00002"), paper("2411.00003")]
    registry = FakeRegistry(set(), queued_today=2)
    await find_papers(settings, SearchArxiv(hits), registry)
    assert [p.arxiv_id for p in registry.queued] == ["2411.00001"]

    full = FakeRegistry(set(), queued_today=3)
    report = await find_papers(settings, SearchArxiv(hits), full)
    assert report.queued_papers == [] and full.queued == []


async def test_discover_queues_nothing_past_the_collections_paper_cap(
    agent_settings: Settings,
) -> None:
    """A collection holding AGENT_MAX_PAPERS_PER_COLLECTION papers gets no more queued."""
    settings = agent_settings.model_copy(update={"agent_max_papers_per_collection": 3})
    hits = [paper("2411.00004"), paper("2411.00005"), paper("2411.00006")]
    held = {("2411.00001", 1), ("2411.00002", 1)}
    registry = FakeRegistry(held)
    await find_papers(settings, SearchArxiv(hits), registry)
    assert [p.arxiv_id for p in registry.queued] == ["2411.00004"]

    full = FakeRegistry(held | {("2411.00003", 1)})
    report = await find_papers(settings, SearchArxiv(hits), full)
    assert report.queued_papers == [] and full.queued == []


async def test_a_failed_arxiv_search_queues_no_papers(agent_settings: Settings) -> None:
    """The search error is logged, not raised, and nothing is queued."""
    registry = FakeRegistry(set())
    report = await find_papers(agent_settings, SearchArxiv([], fails=True), registry)
    assert report.queued_papers == [] and report.found == 0 and registry.queued == []


async def test_a_worker_with_no_budget_left_refuses_the_task(agent_settings: Settings) -> None:
    """A delegation carries what the caller has left; at zero tool calls the worker raises."""
    mesh, discovery = LocalMesh(), Discovery(SearchArxiv([]), open_in(FakeRegistry(set())))
    mesh.register(DiscoveryWorker(discovery, ScriptedLlm(), agent_settings, mesh).skills())
    task = FindTask(
        budget=Budget(tool_calls_left=0, cost_left_usd=0.5), collection_id=COLLECTION, question="q"
    )
    with pytest.raises(BudgetExceededError) as raised:
        await mesh.call(FIND_PAPERS, task)
    assert raised.value.cap == "tool_calls"


def missing_grade(new_papers: bool = True, sufficient: bool = False) -> GradeResult:
    """Return a grade that keeps passage 1 and says the CRAG paper is missing."""
    return GradeResult(
        grades=[PassageGrade(passage=1, relevant=True)], sufficient=sufficient,
        missing="" if sufficient else "the CRAG paper", new_papers=new_papers,
    )


def search_only(searched: list[httpx.Request]) -> httpx.MockTransport:
    """A mock RAG: /search answers one passage, then two."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Answer /search from the passage list."""
        searched.append(request)
        numbers = [1] if len(searched) == 1 else [1, 2]
        return httpx.Response(200, json=[passage_json(n, f"Text {n}.") for n in numbers])

    return httpx.MockTransport(handle)


async def steps_of(
    settings: Settings, discovery: Discovery | None, grader: ScriptedLlm, writer: ScriptedLlm,
) -> tuple[list[str], list[str], ResearchDone]:
    """Run one question; return the step names, the status texts, and the final event."""
    searched: list[httpx.Request] = []
    rag = build_rag_client(settings, transport=search_only(searched))
    graph = build_research_graph(rag, settings, models(grader, writer), discovery)
    steps: list[str] = []
    texts: list[str] = []
    async for event in stream_research(graph, "What is CRAG?", COLLECTION, settings):
        if isinstance(event, ResearchStatus):
            steps.append(event.step)
            texts.append(event.text)
        else:
            done = event
    await rag.aclose()
    return steps, texts, done


async def test_a_grade_that_asks_for_papers_queues_them_and_answers_without_waiting(
    agent_settings: Settings,
) -> None:
    """Not enough and the paper is not held: it is queued, and the run answers at once with a
    notice naming the paper on its way (no written answer, no writer call)."""
    arxiv, registry = SearchArxiv([paper("2411.00002")]), FakeRegistry(set())
    grader = ScriptedLlm(missing_grade(), ArxivQuery(query="CRAG corrective retrieval"))
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Partly [1]."))
    steps, texts, done = await steps_of(
        agent_settings, Discovery(arxiv, open_in(registry)), grader, writer
    )

    assert steps == ["start", "retrieve", "grade", "discover"]
    assert texts[3] == "Queued 1 new paper from arXiv for ingestion"
    assert arxiv.searches[0][0] == "CRAG corrective retrieval"
    assert [p.arxiv_id for p in registry.queued] == ["2411.00002"]
    assert done.answer.pending_papers == [LABEL]
    assert done.answer.limited_by == "papers"
    assert writer.prompts == [] and done.answer.citations == []
    assert "not in the passages" in done.answer.text
    assert f"- {LABEL}" in done.answer.text.splitlines()


async def test_discovery_runs_once_per_question(agent_settings: Settings) -> None:
    """A second "needs papers" grade does not search arXiv again: the run answers with a note."""
    settings = agent_settings.model_copy(update={"agent_max_rewrites": 1})
    arxiv, registry = SearchArxiv([]), FakeRegistry(set())
    grader = ScriptedLlm(
        missing_grade(), ArxivQuery(query="crag"), QueryRewrite(query="CRAG evaluator"),
        missing_grade(),
    )
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Partly [1]."))
    steps, _, done = await steps_of(settings, Discovery(arxiv, open_in(registry)), grader, writer)

    assert steps.count("discover") == 1 and len(arxiv.searches) == 1
    assert done.answer.limited_by == "rewrites" and done.answer.pending_papers == []


async def test_no_new_papers_falls_back_to_a_rewrite(agent_settings: Settings) -> None:
    """When the search adds nothing, the loop rewrites the query instead of searching again."""
    arxiv, registry = SearchArxiv([]), FakeRegistry(set())
    grader = ScriptedLlm(
        missing_grade(), ArxivQuery(query="crag"), QueryRewrite(query="CRAG evaluator"),
        missing_grade(sufficient=True),
    )
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="CRAG [1]."))
    steps, texts, _ = await steps_of(
        agent_settings, Discovery(arxiv, open_in(registry)), grader, writer
    )

    assert steps == ["start", "retrieve", "grade", "discover", "rewrite", "retrieve", "grade"]
    assert texts[3] == "No new papers found on arXiv"


async def test_without_discovery_a_missing_paper_is_a_rewrite(agent_settings: Settings) -> None:
    """The grade may ask for new papers, but a graph built without discovery just rewrites."""
    grader = ScriptedLlm(
        missing_grade(), QueryRewrite(query="CRAG evaluator"), missing_grade(sufficient=True)
    )
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="CRAG [1]."))
    steps, _, _ = await steps_of(agent_settings, None, grader, writer)
    assert "discover" not in steps and steps[3] == "rewrite"


def test_after_a_delegation_the_loop_answers_when_papers_were_queued() -> None:
    """Queued papers are not searchable yet, so the run answers; none leads to a rewrite."""
    base = {"question": "q", "collection_id": COLLECTION, "trace_id": "t"}
    queued = {**base, "pending_papers": ["A Paper"], "decision": "rewrite"}
    none = {**base, "pending_papers": [], "decision": "rewrite"}
    assert route_after_grade(queued, 2) == "synthesize"
    assert route_after_grade(none, 2) == "rewrite"
    assert route_after_grade({**none, "rewrites": 2}, 2) == "synthesize"
