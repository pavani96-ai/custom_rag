"""Tests for the workers as services (milestone 4): MCP tools, A2A delegation, one trace.

The five worker apps run in this process; an httpx transport routes each worker's URL to its
ASGI app, so a call goes through the real MCP and A2A code and the real HTTP framing, with a
mocked RAG, scripted models, and fake arXiv and registry (no real service).
"""

import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID, passage_json
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_agent_discovery import SearchArxiv, missing_grade, open_in
from test_agent_ingestion import FakeRegistry, paper
from test_agent_rag_client import Recorder
from test_agent_research import ScriptedLlm, grade, models

from agents.exceptions import BudgetExceededError, ModelOutputError, RagError, WorkerError
from agents.llm.schemas import ArxivQuery, DraftAnswer, RouteChoice
from agents.papers.discovery import Discovery
from agents.retrieval.auth import user_token_scope
from agents.retrieval.factory import build_rag_client
from agents.supervisor.research import build_research_graph, build_supervisor_graph, stream_research
from agents.supervisor.schemas import ResearchDone, ResearchStatus
from agents.supervisor.state import Route
from agents.workers import contracts
from agents.workers.directory import WORKER_NAMES, worker_url
from agents.workers.runtime import failure_of, raise_failure
from agents.workers.services.discovery import DiscoveryWorker
from agents.workers.services.grader import GraderWorker
from agents.workers.services.ingestion import IngestionWorker
from agents.workers.services.retrieval import RetrievalWorker
from agents.workers.services.synthesizer import SynthesizerWorker
from agents.workers.transport.a2a_client import A2aPeers
from agents.workers.transport.mcp_client import RemoteMesh
from agents.workers.transport.server import build_worker_app
from app.config.settings import Settings

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)
BUDGET = contracts.Budget(tool_calls_left=20, cost_left_usd=0.5)
LABEL = "A Paper (arXiv:2411.00002v1, https://arxiv.org/abs/2411.00002v1)"


class HostRouter(httpx.AsyncBaseTransport):
    """Sends each request to the ASGI app registered for its host and port."""

    def __init__(self) -> None:
        """Start with no apps."""
        self.apps: dict[str, httpx.AsyncBaseTransport] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Route by host:port; an unregistered address is a refused connection."""
        transport = self.apps.get(f"{request.url.host}:{request.url.port}")
        if transport is None:
            raise httpx.ConnectError("connection refused", request=request)
        return await transport.handle_async_request(request)


@asynccontextmanager
async def worker_services(
    settings: Settings, rag: httpx.MockTransport, grader: ScriptedLlm, writer: ScriptedLlm,
    discovery: Discovery, skip: tuple[str, ...] = (),
) -> AsyncIterator[HostRouter]:
    """Run the five worker apps behind one router; `skip` leaves a worker out (it is down)."""
    router = HostRouter()
    peers = A2aPeers(settings, transport=router)
    rag_client = build_rag_client(settings, transport=rag)
    skills = {
        "retrieval": RetrievalWorker(rag_client).skills(),
        "grader": GraderWorker(grader, settings, peers).skills(),
        "synthesizer": SynthesizerWorker(writer, settings).skills(),
        "discovery": DiscoveryWorker(discovery, grader, settings, peers).skills(),
        "ingestion": IngestionWorker(discovery, settings, peers).skills(),
    }
    async with AsyncExitStack() as stack:
        for name in WORKER_NAMES:
            if name in skip:
                continue
            app = build_worker_app(name, skills[name], settings)
            await stack.enter_async_context(app.router.lifespan_context(app))
            router.apps[worker_url(settings, name).split("//")[1]] = httpx.ASGITransport(app=app)
        yield router
    await rag_client.aclose()


def search_rag(seen: list[httpx.Request]) -> httpx.MockTransport:
    """A mock RAG: /search answers one passage, then two; /ask is not used here."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Record the request and answer from the passage list."""
        seen.append(request)
        numbers = [1] if len(seen) == 1 else [1, 2]
        return httpx.Response(200, json=[passage_json(n, f"Text {n}.") for n in numbers])

    return httpx.MockTransport(handle)


def idle_discovery() -> Discovery:
    """A discovery over a fake arXiv that finds one new paper and an empty registry."""
    return Discovery(SearchArxiv([paper("2411.00002")]), open_in(FakeRegistry(set())))


def descends_from(
    span: ReadableSpan, ancestor: ReadableSpan, by_id: dict[int, ReadableSpan]
) -> bool:
    """True when `ancestor` is on the span's chain of parents (the A2A SDK adds spans between)."""
    parent = span.parent
    while parent is not None:
        if parent.span_id == ancestor.context.span_id:
            return True
        parent = by_id[parent.span_id].parent if parent.span_id in by_id else None
    return False


def test_every_skill_is_declared_once_for_a_known_worker() -> None:
    """Names are unique and each skill belongs to a worker in the registry."""
    assert len({spec.name for spec in contracts.SKILLS}) == len(contracts.SKILLS)
    assert {spec.worker for spec in contracts.SKILLS} <= set(WORKER_NAMES)


def test_a_failure_crosses_a_transport_and_is_raised_again_as_its_own_type() -> None:
    """RAG status, model stage, and cap name survive; an unexpected error gets a fixed text."""
    for exc in (RagError("no access", 403), ModelOutputError("agent_grade")):
        with pytest.raises(type(exc)) as raised:
            raise_failure(failure_of(exc, "grader"))
        assert str(raised.value) == str(exc)
    with pytest.raises(RagError) as rag:
        raise_failure(failure_of(RagError("no access", 403), "retrieval"))
    assert rag.value.status_code == 403
    with pytest.raises(BudgetExceededError) as budget:
        raise_failure(failure_of(BudgetExceededError("cost_usd", 1.0, 0.5), "grader"))
    assert budget.value.cap == "cost_usd"
    unexpected = failure_of(KeyError("secret user text"), "grader")
    assert unexpected.kind == "other" and "secret" not in unexpected.message
    with pytest.raises(WorkerError):
        raise_failure(unexpected)


async def test_a_worker_serves_its_agent_card_and_health(agent_settings: Settings) -> None:
    """The card lists the worker's skills at /.well-known/agent-card.json; /health answers."""
    async with worker_services(
        agent_settings, search_rag([]), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        async with httpx.AsyncClient(transport=router, base_url="http://127.0.0.1:8202") as http:
            card = (await http.get("/.well-known/agent-card.json")).json()
            health = (await http.get("/health")).json()
    names = {skill["id"] for skill in card["skills"]}
    assert card["name"] == "querymesh-grader" and card["url"] == "http://127.0.0.1:8202/"
    assert names == {
        "grade_passages", "rewrite_query", "classify_question", "condense_question",
        "summarize_history",
    }
    assert health == {"status": "ok", "worker": "grader"}


async def test_the_supervisor_calls_a_skill_as_an_mcp_tool(agent_settings: Settings) -> None:
    """A search task goes over MCP to the retrieval worker and comes back as typed passages."""
    seen: list[httpx.Request] = []
    async with worker_services(
        agent_settings, search_rag(seen), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        mesh = RemoteMesh(agent_settings, transport=router)
        task = contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="crag", top_k=5)
        report = await mesh.call(contracts.SEARCH, task)
    assert [p.page for p in report.passages] == [1]
    assert seen[0].url.path == f"/collections/{COLLECTION}/search"


async def test_the_callers_token_reaches_the_rag_through_the_worker(
    agent_settings: Settings,
) -> None:
    """The signed-in user's token travels in a header and the RAG sees it, not the service's."""
    seen: list[httpx.Request] = []
    async with worker_services(
        agent_settings, search_rag(seen), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        task = contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="crag", top_k=5)
        with user_token_scope("user-token"):
            await RemoteMesh(agent_settings, transport=router).call(contracts.SEARCH, task)
        await RemoteMesh(agent_settings, transport=router).call(contracts.SEARCH, task)
    assert seen[0].headers["authorization"] == "Bearer user-token"
    assert "authorization" not in seen[1].headers


async def test_a_rag_error_in_a_worker_is_raised_with_its_status(
    agent_settings: Settings,
) -> None:
    """A RAG 403 inside the retrieval worker reaches the supervisor as RagError(403)."""
    refused = httpx.MockTransport(Recorder(httpx.Response(403, json={"detail": "no access"})))
    async with worker_services(
        agent_settings, refused, ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        task = contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="crag", top_k=5)
        with pytest.raises(RagError) as raised:
            await RemoteMesh(agent_settings, transport=router).call(contracts.SEARCH, task)
    assert raised.value.status_code == 403


async def test_a_task_with_no_budget_is_refused_over_mcp(agent_settings: Settings) -> None:
    """The remaining budget travels in the task; at zero the worker refuses and the cap name
    comes back."""
    seen: list[httpx.Request] = []
    async with worker_services(
        agent_settings, search_rag(seen), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        broke = contracts.Budget(tool_calls_left=0, cost_left_usd=0.5)
        task = contracts.SearchTask(budget=broke, collection_id=COLLECTION, query="crag", top_k=5)
        with pytest.raises(BudgetExceededError) as raised:
            await RemoteMesh(agent_settings, transport=router).call(contracts.SEARCH, task)
    assert raised.value.cap == "tool_calls" and seen == []


async def test_a_worker_that_is_down_is_a_clear_error(agent_settings: Settings) -> None:
    """No answer from the worker's address is a WorkerError that names the worker."""
    async with worker_services(
        agent_settings, search_rag([]), ScriptedLlm(), ScriptedLlm(), idle_discovery(),
        skip=("retrieval",),
    ) as router:
        task = contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="crag", top_k=5)
        with pytest.raises(WorkerError, match="retrieval worker did not answer"):
            await RemoteMesh(agent_settings, transport=router).call(contracts.SEARCH, task)


async def test_the_grader_delegates_to_discovery_over_a2a(agent_settings: Settings) -> None:
    """A grade that needs papers sends one A2A task to Discovery, which sends one to Ingestion;
    the grade report names the queued title and counts both hops."""
    registry = FakeRegistry(set())
    discovery = Discovery(SearchArxiv([paper("2411.00002")]), open_in(registry))
    grader = ScriptedLlm(missing_grade(), ArxivQuery(query="crag"))
    async with worker_services(
        agent_settings, search_rag([]), grader, ScriptedLlm(), discovery
    ) as router:
        passages = (await RemoteMesh(agent_settings, transport=router).call(
            contracts.SEARCH,
            contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="q", top_k=5),
        )).passages
        task = contracts.GradeTask(
            budget=BUDGET, collection_id=COLLECTION, question="What is CRAG?", passages=passages,
            can_discover=True,
        )
        report = await RemoteMesh(agent_settings, transport=router).call(contracts.GRADE, task)
    assert report.delegated and report.pending_papers == [LABEL]
    assert report.tool_calls_used == 2 and report.cost_usd == pytest.approx(0.02)
    assert [p.arxiv_id for p in registry.queued] == ["2411.00002"]


async def test_a_peer_that_is_down_costs_the_delegation_not_the_grade(
    agent_settings: Settings,
) -> None:
    """With Discovery unreachable the grade stands, and the report says the delegation failed."""
    grader = ScriptedLlm(missing_grade())
    async with worker_services(
        agent_settings, search_rag([]), grader, ScriptedLlm(), idle_discovery(),
        skip=("discovery",),
    ) as router:
        passages = (await RemoteMesh(agent_settings, transport=router).call(
            contracts.SEARCH,
            contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="q", top_k=5),
        )).passages
        task = contracts.GradeTask(
            budget=BUDGET, collection_id=COLLECTION, question="q", passages=passages,
            can_discover=True,
        )
        report = await RemoteMesh(agent_settings, transport=router).call(contracts.GRADE, task)
    assert report.delegated and report.pending_papers == []
    assert "discovery worker did not answer" in (report.peer_error or "")
    assert [p.page for p in report.relevant] == [1]


async def test_a_bad_a2a_task_is_refused(agent_settings: Settings) -> None:
    """A message that names an unknown skill fails the task; the peer client raises."""
    async with worker_services(
        agent_settings, search_rag([]), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        peers = A2aPeers(agent_settings, transport=router)
        bad = contracts.SkillSpec(
            "discovery", "no_such_skill", "d", contracts.FindTask, contracts.FindReport
        )
        task = contracts.FindTask(budget=BUDGET, collection_id=COLLECTION, question="q")
        with pytest.raises(WorkerError, match="refused"):
            await peers.call(bad, task)


async def test_a_question_that_needs_papers_visits_four_agents_as_one_trace(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    """Milestone 4's check: a research question runs through retrieval, the grader, discovery,
    and ingestion, with two A2A hops, all under the question's one trace. The synthesizer is not
    called: with papers queued the answer is the notice, not a written answer."""
    settings = agent_settings.model_copy(update={"agent_workers": "remote"})
    registry = FakeRegistry(set())
    discovery = Discovery(SearchArxiv([paper("2411.00002")]), open_in(registry))
    grader = ScriptedLlm(missing_grade(), ArxivQuery(query="crag corrective retrieval"))
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Partly [1]."))
    async with worker_services(settings, search_rag([]), grader, writer, discovery) as router:
        graph = build_supervisor_graph(RemoteMesh(settings, transport=router), settings, True)
        steps: list[str] = []
        async for event in stream_research(graph, "What is CRAG?", COLLECTION, settings):
            if isinstance(event, ResearchStatus):
                steps.append(event.step)
            else:
                done = event
    assert isinstance(done, ResearchDone)
    assert steps == ["start", "retrieve", "grade", "discover"]
    assert done.answer.pending_papers == [LABEL] and done.answer.limited_by == "papers"
    assert [p.arxiv_id for p in registry.queued] == ["2411.00002"]

    finished = spans.get_finished_spans()
    trace_ids = {format(s.context.trace_id, "032x") for s in finished if s.name != "question"}
    assert trace_ids == {done.trace_id}
    served = {s.attributes["worker.name"] for s in finished if s.name.startswith("worker.")}
    assert served == set(WORKER_NAMES) - {"synthesizer"} and writer.prompts == []
    hops = {s.name: s for s in finished if s.name.startswith("a2a.send.")}
    assert set(hops) == {
        "a2a.send.discovery.find_papers", "a2a.send.ingestion.queue_papers",
        "a2a.send.retrieval.list_papers",
    }
    for name, hop in hops.items():
        worker_span = next(
            s for s in finished
            if s.name == name.replace("a2a.send.", "worker.")
            and s.attributes["worker.transport"] == "a2a"
        )
        assert descends_from(worker_span, hop, {x.context.span_id: x for x in finished})


def ask_rag(seen: list[httpx.Request]) -> httpx.MockTransport:
    """A mock RAG whose /ask answers with one cited source and whose /search answers a passage."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Record the request; answer /ask with an Answer, any other route with a passage."""
        seen.append(request)
        if request.url.path.endswith("/ask"):
            source = {"source_id": 1, "passage": passage_json(1), "rerank_score": 0.9}
            return httpx.Response(200, json={"answer": "CRAG is X [1].", "sources": [source]})
        return httpx.Response(200, json=[passage_json(1, "Text 1.")])

    return httpx.MockTransport(handle)


async def lookup_run(
    settings: Settings, route: Route, seen: list[httpx.Request]
) -> tuple[list[str], ResearchDone]:
    """Run one question with the lookup route on and the grader classifying it as `route`."""
    on = settings.model_copy(update={"agent_lookup_route": True})
    grader = ScriptedLlm(RouteChoice(route=route), grade(1, total=1))
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="CRAG [1]."))
    rag = build_rag_client(on, transport=ask_rag(seen))
    graph = build_research_graph(rag, on, models(grader, writer))
    steps: list[str] = []
    async for event in stream_research(graph, "What is CRAG?", COLLECTION, on):
        if isinstance(event, ResearchStatus):
            steps.append(event.step)
        else:
            done = event
    await rag.aclose()
    return steps, done


async def test_a_simple_lookup_goes_straight_to_the_rags_own_answer(
    agent_settings: Settings,
) -> None:
    """With the lookup route on, a question classified "lookup" is answered by /ask alone: no
    search, no grading, and the RAG's sources become the answer's citations."""
    seen: list[httpx.Request] = []
    steps, done = await lookup_run(agent_settings, "lookup", seen)
    assert steps == ["start", "classify"]
    assert [r.url.path.rsplit("/", 1)[1] for r in seen] == ["ask"]
    assert done.answer.text == "CRAG is X [1]." and done.answer.citations[0].marker == 1


async def test_an_off_topic_question_is_refused_before_any_search(
    agent_settings: Settings,
) -> None:
    """A question classified "off_topic" ends after the classify call: no search, no grading,
    no writer call, and the fixed refusal."""
    seen: list[httpx.Request] = []
    steps, done = await lookup_run(agent_settings, "off_topic", seen)
    assert steps == ["start", "classify"] and seen == []
    assert done.answer.limited_by == "not_research" and done.answer.citations == []
    assert "not about the research papers" in done.answer.text


async def test_a_research_question_still_runs_the_loop_when_the_route_is_on(
    agent_settings: Settings,
) -> None:
    """Classified "research", the question is searched, graded, and answered as before."""
    seen: list[httpx.Request] = []
    steps, done = await lookup_run(agent_settings, "research", seen)
    assert steps == ["start", "classify", "retrieve", "grade"]
    assert [r.url.path.rsplit("/", 1)[1] for r in seen] == ["search"]
    assert json.loads(seen[0].content)["multihop"] is False
    assert done.answer.text == "CRAG [1]."


async def test_a_summary_goes_to_the_rags_own_answer(agent_settings: Settings) -> None:
    """Classified "summary", the question is answered by /ask alone (the RAG reads the whole
    paper), like a lookup."""
    seen: list[httpx.Request] = []
    steps, done = await lookup_run(agent_settings, "summary", seen)
    assert steps == ["start", "classify"]
    assert [r.url.path.rsplit("/", 1)[1] for r in seen] == ["ask"]
    assert done.answer.citations[0].marker == 1


async def test_a_multihop_question_runs_the_loop_with_a_split_search(
    agent_settings: Settings,
) -> None:
    """Classified "multihop", the loop searches with multihop on, so the RAG searches the parts."""
    seen: list[httpx.Request] = []
    steps, _ = await lookup_run(agent_settings, "multihop", seen)
    assert steps == ["start", "classify", "retrieve", "grade"]
    assert json.loads(seen[0].content)["multihop"] is True


class FlakyRouter(HostRouter):
    """Refuses the first `refusals` connections to every worker, then routes as usual."""

    def __init__(self, refusals: int) -> None:
        """Start with no apps and `refusals` refused connections left; count every attempt."""
        super().__init__()
        self.refusals = refusals
        self.attempts = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Refuse while refusals are left, else route by host:port."""
        self.attempts += 1
        if self.refusals > 0:
            self.refusals -= 1
            raise httpx.ConnectError("connection refused", request=request)
        return await super().handle_async_request(request)


async def test_a_worker_that_is_down_is_tried_again_and_a_late_start_is_reached(
    agent_settings: Settings,
) -> None:
    """Connect failures are retried with backoff; the worker coming up in time answers; a worker
    that stays down is tried the capped number of times, then is a clear error."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        """Record the wait instead of sleeping."""
        waits.append(seconds)

    async with worker_services(
        agent_settings, search_rag([]), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        flaky = FlakyRouter(refusals=2)
        flaky.apps = router.apps
        task = contracts.SearchTask(budget=BUDGET, collection_id=COLLECTION, query="crag", top_k=5)
        mesh = RemoteMesh(agent_settings, transport=flaky, sleep=sleep)
        report = await mesh.call(contracts.SEARCH, task)
        assert len(report.passages) == 1 and len(waits) == 2
        down = FlakyRouter(refusals=100)
        with pytest.raises(WorkerError, match="retrieval worker did not answer"):
            await RemoteMesh(agent_settings, transport=down, sleep=sleep).call(
                contracts.SEARCH, task
            )
    assert down.attempts == agent_settings.agent_worker_max_attempts


async def test_a_call_that_reached_the_worker_and_failed_is_not_repeated(
    agent_settings: Settings,
) -> None:
    """A worker that answers with an error is raised at once, with no second attempt."""
    seen: list[httpx.Request] = []
    async with worker_services(
        agent_settings, search_rag(seen), ScriptedLlm(), ScriptedLlm(), idle_discovery()
    ) as router:
        broke = contracts.Budget(tool_calls_left=0, cost_left_usd=0.5)
        task = contracts.SearchTask(budget=broke, collection_id=COLLECTION, query="q", top_k=5)
        counter = FlakyRouter(refusals=0)
        counter.apps = router.apps
        with pytest.raises(BudgetExceededError):
            await RemoteMesh(agent_settings, transport=counter).call(contracts.SEARCH, task)
    assert seen == []


async def test_the_retrieval_worker_says_who_the_rag_verified(agent_settings: Settings) -> None:
    """`who_am_i` asks the RAG's /me with the caller's token and returns the user ID it gave."""
    user = "00000000-0000-4000-8000-0000000000aa"
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        """Answer /me with the verified user."""
        seen.append(request)
        return httpx.Response(200, json={"user_id": user})

    async with worker_services(
        agent_settings, httpx.MockTransport(handle), ScriptedLlm(), ScriptedLlm(),
        idle_discovery(),
    ) as router:
        task = contracts.WhoTask(budget=BUDGET)
        with user_token_scope("signed-in-token"):
            report = await RemoteMesh(agent_settings, transport=router).call(
                contracts.WHO_AM_I, task
            )
    assert str(report.user_id) == user and seen[0].url.path == "/me"
