"""The supervisor: a LangGraph graph over the workers (retrieve, grade, rewrite, answer).

    retrieve -> grade --enough--------------------------> synthesize -> END
                  |  rewrite (at most AGENT_MAX_REWRITES)
                  +--> rewrite -> retrieve
                  |  papers queued (the grader asked Discovery for them)
                  +--> synthesize

Every step calls a worker skill through a `Caller` (`agents/workers`): in this process
(`LocalMesh`: the CLI, the evals, the tests) or as MCP tool calls to the worker services
(`RemoteMesh`). The supervisor holds no model and no client of its own. The grader may hand a
missing-papers search to Discovery, and Discovery the queueing to Ingestion, over A2A (peer
delegation: no supervisor hop); the supervisor sees only the grade report, which names the
titles queued. With AGENT_LOOKUP_ROUTE on, a first step classifies the question and a simple
lookup goes straight to the RAG's own answer; a question that only asks which papers exist is
answered from the document list.

The run does not wait for queued papers (owner, 2026-12-10: ingesting while the user waited
took minutes): it answers from the passages it has and returns the titles in
`CitedAnswer.pending_papers`, so the user can ask again once they are in. The caps of
`guarded_node` and LangGraph's recursion limit end every run; a run stopped by a cap answers
with the passages that passed grading and says so.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial
from typing import Literal
from uuid import UUID, uuid4

import structlog
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from opentelemetry import trace

from agents.llm.client import ModelOutputError
from agents.llm.factory import ResearchModels
from agents.llm.prompts import (
    ANSWER_FAILED,
    CATALOG_EMPTY,
    CATALOG_HEADER,
    CATALOG_MORE,
    CATALOG_UNREADY,
    CHAT_REPLIES,
    CITATION_REJECTED,
    INJECTION_BLOCKED,
    LIMIT_WITH_PASSAGES,
)
from agents.middleware.limits import BudgetExceededError, Limits
from agents.middleware.node import StateUpdate, guarded_node
from agents.papers.discovery import Discovery
from agents.retrieval.client import RagClient
from agents.retrieval.models import Answer, DocumentOut, Passage
from agents.screening.chat_patterns import is_catalog_question
from agents.screening.screen import screen_question
from agents.supervisor.graph import LIMIT_REACHED, NO_PASSAGES, MeshGraph, cited_answer
from agents.supervisor.state import Citation, CitedAnswer, MeshState
from agents.workers.contracts import (
    ASK,
    CLASSIFY,
    GRADE,
    LIST_PAPERS,
    REWRITE,
    SEARCH,
    WRITE,
    AskTask,
    Budget,
    ClassifyTask,
    GradeTask,
    ListTask,
    RewriteTask,
    SearchTask,
    WriteTask,
)
from agents.workers.runtime import Caller
from agents.workers.wiring import build_local_mesh
from app.config.settings import Settings
from app.observability.tracing import current_trace_id

tracer = trace.get_tracer(__name__)
logger = structlog.get_logger(__name__)

CATALOG_LISTED = 50  # documents named in a catalog answer; the rest are counted
Step = Literal[
    "start", "classify", "lookup", "retrieve", "grade", "rewrite", "discover", "synthesize"
]

STARTED = "Starting the research run"
CLASSIFIED = "Checked the question type"
SEARCHED = "Searched: {found} passages"
CHECKED = "Checked: kept {kept} of {found}"
SEARCHED_AGAIN = "Searched again with a new question"
DISCOVERED = "Queued {added} new {noun} from arXiv for ingestion"
NOTHING_NEW = "No new papers found on arXiv"


@dataclass(frozen=True)
class ResearchStatus:
    """A step that just finished, and the step that runs next (what a progress view shows)."""

    step: Step
    text: str  # safe to show: counts only, never question or passage text
    next: Step
    found: int | None = None  # passages found so far (set after a search or a grade)
    kept: int | None = None  # passages the grader kept (set after a grade)


@dataclass(frozen=True)
class ResearchDone:
    """The end of a run: its trace, its answer, the passages the grader kept, and its usage."""

    trace_id: str
    answer: CitedAnswer
    relevant: list[Passage]
    steps: int = 0
    cost_usd: float = 0.0  # the agents' own model calls (grader, rewrite, query, writer)


ResearchEvent = ResearchStatus | ResearchDone


def current_query(state: MeshState) -> str:
    """Return the query to search now: the last rewrite, or the question itself."""
    queries = state.get("queries")
    return queries[-1] if queries else state["question"]


def merge_passages(known: list[Passage], found: list[Passage]) -> list[Passage]:
    """Add the newly found passages after the known ones, skipping any chunk seen before."""
    seen = {p.chunk_id for p in known}
    return known + [p for p in found if p.chunk_id not in seen]


def route_at_start(
    state: MeshState, lookup_route: bool
) -> Literal["catalog", "classify", "retrieve"]:
    """List the documents for a question that only asks which exist; classify it when the
    supervisor's lookup route is on; else search."""
    if is_catalog_question(state["question"]):
        return "catalog"
    return "classify" if lookup_route else "retrieve"


def route_after_classify(state: MeshState) -> Literal["lookup", "retrieve"]:
    """Send a simple lookup to the RAG's own answer; anything else to the research loop."""
    return "lookup" if state.get("route") == "lookup" else "retrieve"


def catalog_text(documents: list[DocumentOut]) -> str:
    """Write the document list: ready files by name (each once), then a count of the others."""
    ready = sorted({doc.filename for doc in documents if doc.status == "ready"})
    others = len({doc.filename for doc in documents} - set(ready))
    lines = []
    if ready:
        lines.append(CATALOG_HEADER.format(count=len(ready), noun=plural("document", len(ready))))
        lines += [f"- {name}" for name in ready[:CATALOG_LISTED]]
    else:
        lines.append(CATALOG_EMPTY)
    if len(ready) > CATALOG_LISTED:
        lines.append(CATALOG_MORE.format(more=len(ready) - CATALOG_LISTED))
    if others:
        lines.append(CATALOG_UNREADY.format(count=others, noun=plural("document", others)))
    return "\n".join(lines)


def plural(noun: str, count: int) -> str:
    """Return the noun, with an "s" unless the count is one."""
    return noun if count == 1 else f"{noun}s"


def route_after_grade(state: MeshState, max_rewrites: int) -> Literal["rewrite", "synthesize"]:
    """Answer when papers were queued (they are not searchable yet); else rewrite or answer."""
    if state.get("pending_papers"):
        return "synthesize"
    return rewrite_or_answer(state, max_rewrites)


def rewrite_or_answer(state: MeshState, max_rewrites: int) -> Literal["rewrite", "synthesize"]:
    """Rewrite while the grade says "not enough" and rewrites are left; otherwise answer."""
    wants_rewrite = state.get("decision") == "rewrite"
    return "rewrite" if wants_rewrite and state.get("rewrites", 0) < max_rewrites else "synthesize"


def budget_of(state: MeshState, settings: Settings) -> Budget:
    """Return what the question has left of its tool-call and cost caps (passed to a worker)."""
    return Budget(
        tool_calls_left=settings.agent_max_tool_calls - state.get("tool_calls", 0),
        cost_left_usd=settings.agent_max_cost_usd - state.get("cost_usd", 0.0),
    )


def lookup_answer(answer: Answer) -> CitedAnswer:
    """Turn the RAG's own answer into the supervisor's cited answer (sources become citations)."""
    citations = [
        Citation(
            marker=source.source_id, chunk_id=source.passage.chunk_id,
            document_id=source.passage.document_id, filename=source.passage.filename,
            page=source.passage.page,
        )
        for source in answer.sources
    ]
    return CitedAnswer(text=answer.answer, citations=citations)


def build_research_graph(
    rag: RagClient, settings: Settings, models: ResearchModels, discovery: Discovery | None = None
) -> MeshGraph:
    """Compile the supervisor over workers that run in this process (the CLI, evals, tests).

    Without discovery the grader is told it cannot delegate and the loop only rewrites.
    """
    mesh = build_local_mesh(rag, settings, models, discovery)
    return build_supervisor_graph(mesh, settings, can_discover=discovery is not None)


def build_supervisor_graph(mesh: Caller, settings: Settings, can_discover: bool) -> MeshGraph:
    """Compile the supervisor graph over a mesh of workers (local or remote)."""
    limits = Limits.from_settings(settings)

    @guarded_node("classify", limits)
    async def classify(state: MeshState) -> StateUpdate:
        """Ask the grader whether the question is a simple lookup or needs the research loop."""
        task = ClassifyTask(budget=budget_of(state, settings), question=state["question"])
        report = await mesh.call(CLASSIFY, task)
        return {"route": report.route, "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd}

    @guarded_node("lookup", limits)
    async def lookup(state: MeshState) -> StateUpdate:
        """Answer a simple lookup with the RAG's own routed, cited answer."""
        task = AskTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            question=state["question"],
        )
        report = await mesh.call(ASK, task)
        assert report.answer is not None  # a report without an error always has its answer
        return {
            "answer": lookup_answer(report.answer),
            "tool_calls": state.get("tool_calls", 0) + 1,
        }

    @guarded_node("retrieve", limits)
    async def retrieve(state: MeshState) -> StateUpdate:
        """Search the RAG with the current query and add what is new to the passages."""
        task = SearchTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            query=current_query(state), top_k=settings.rag_search_top_k,
        )
        report = await mesh.call(SEARCH, task)
        return {
            "passages": merge_passages(state.get("passages", []), report.passages),
            "tool_calls": state.get("tool_calls", 0) + 1,
        }

    @guarded_node("grade", limits)
    async def grade(state: MeshState) -> StateUpdate:
        """Keep the relevant passages and decide whether they are enough.

        When the grade says the missing part is in papers the collection lacks, the grader asks
        Discovery for them itself and the report names the titles queued. A grade reply that is
        unusable (for example cut off at the output cap) after an earlier grade keeps the
        passages that earlier grade kept and goes on to the answer; with none kept yet the error
        stands, because nothing graded can be quoted.
        """
        discoveries = state.get("discoveries", 0)
        task = GradeTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            question=state["question"], passages=state.get("passages", []),
            can_discover=can_discover and discoveries < settings.agent_max_discoveries,
        )
        try:
            report = await mesh.call(GRADE, task)
        except ModelOutputError:
            if not state.get("relevant"):
                raise
            logger.warning("grade_reply_unusable", kept=len(state["relevant"]))
            return {"decision": "enough", "missing": ""}
        update: StateUpdate = {
            "relevant": report.relevant, "missing": report.missing,
            "decision": "enough" if report.sufficient else "rewrite",
            "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd,
            "tool_calls": state.get("tool_calls", 0) + report.tool_calls_used,
        }
        if report.delegated:
            update["discoveries"] = discoveries + 1
            update["pending_papers"] = report.pending_papers
        return update

    @guarded_node("rewrite", limits)
    async def rewrite(state: MeshState) -> StateUpdate:
        """Write a new query for what the passages did not cover."""
        tried = state.get("queries") or [state["question"]]
        task = RewriteTask(
            budget=budget_of(state, settings), question=state["question"], tried=tried,
            missing=state.get("missing", ""),
        )
        report = await mesh.call(REWRITE, task)
        return {
            "queries": [*tried, report.query], "rewrites": state.get("rewrites", 0) + 1,
            "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd,
        }

    @guarded_node("synthesize", limits)
    async def synthesize(state: MeshState) -> StateUpdate:
        """Write the answer from the kept passages, or say there is nothing to answer from."""
        relevant = state.get("relevant", [])
        if not relevant:
            return {"answer": CitedAnswer(text=NO_PASSAGES, citations=[])}
        missing = state.get("missing", "") if state.get("decision") == "rewrite" else ""
        task = WriteTask(
            budget=budget_of(state, settings), question=state["question"], passages=relevant,
            missing=missing,
        )
        report = await mesh.call(WRITE, task)
        if report.outcome == "citation_rejected":
            rejected = CitedAnswer(text=CITATION_REJECTED, citations=[], limited_by="citations")
            return {"answer": rejected}
        if report.outcome == "unusable" or report.answer is None:
            return {"answer": limited_answer("answer", state, settings, ANSWER_FAILED)}
        limited_by = "papers" if state.get("pending_papers") else "rewrites" if missing else None
        answer = report.answer.model_copy(update={"limited_by": limited_by})
        return {"answer": answer, "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd}

    @guarded_node("catalog", limits)
    async def catalog(state: MeshState) -> StateUpdate:
        """Answer "which papers do you have" from the document list: no search, no model call."""
        task = ListTask(budget=budget_of(state, settings), collection_id=state["collection_id"])
        report = await mesh.call(LIST_PAPERS, task)
        return {"answer": CitedAnswer(text=catalog_text(report.documents), citations=[])}

    graph = StateGraph(MeshState)
    graph.add_node("catalog", catalog)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("synthesize", synthesize)
    if settings.agent_lookup_route:
        graph.add_node("classify", classify)
        graph.add_node("lookup", lookup)
        graph.add_conditional_edges(
            "classify", route_after_classify, {"lookup": "lookup", "retrieve": "retrieve"}
        )
        graph.add_edge("lookup", END)
    graph.add_conditional_edges(
        START, partial(route_at_start, lookup_route=settings.agent_lookup_route),
        {"catalog": "catalog", "classify": "classify", "retrieve": "retrieve"}
        if settings.agent_lookup_route else {"catalog": "catalog", "retrieve": "retrieve"},
    )
    graph.add_edge("catalog", END)
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", partial(route_after_grade, max_rewrites=settings.agent_max_rewrites),
        {"rewrite": "rewrite", "synthesize": "synthesize"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("synthesize", END)
    return graph.compile()


async def stream_research(
    graph: MeshGraph, question: str, collection_id: UUID, settings: Settings
) -> AsyncIterator[ResearchEvent]:
    """Run one question through the research graph in its own trace, yielding progress.

    One ResearchStatus per finished step, then one ResearchDone. A cap or the recursion limit
    ends the run with what passed grading so far.
    """
    with tracer.start_as_current_span("question"):
        trace_id = current_trace_id() or uuid4().hex
        if settings.agent_injection_screen and (category := await screen_question(question)):
            logger.info("question_blocked", category=category)
            reply = CHAT_REPLIES.get(category)
            limit = "not_research" if reply else "blocked"
            blocked = CitedAnswer(text=reply or INJECTION_BLOCKED, citations=[], limited_by=limit)
            yield ResearchDone(trace_id, blocked, [])
            return
        state: MeshState = {
            "question": question, "collection_id": collection_id, "trace_id": trace_id,
        }
        first: Step = "classify" if settings.agent_lookup_route else "retrieve"
        yield ResearchStatus("start", STARTED, first)
        config = {"recursion_limit": settings.agent_recursion_limit}
        try:
            async for update in graph.astream(state, config, stream_mode="updates"):
                for node, change in update.items():
                    state = {**state, **change}
                    for status in progress_after(node, state, change, settings):
                        yield status
            answer = state["answer"]
        except BudgetExceededError as exc:
            answer = limited_answer(exc.cap, state, settings)
        except GraphRecursionError:
            answer = limited_answer("recursion", state, settings)
    answer = answer.model_copy(update={"pending_papers": state.get("pending_papers", [])})
    yield ResearchDone(
        trace_id, answer, state.get("relevant", []), state.get("steps", 0),
        state.get("cost_usd", 0.0),
    )


def progress_after(
    node: str, state: MeshState, change: StateUpdate, settings: Settings
) -> list[ResearchStatus]:
    """Describe the steps a node just finished and which step runs next (none: the answer step).

    A grade that delegated to Discovery reports two steps: the grade, then the discovery it
    asked for (which the supervisor does not run itself).
    """
    found = len(state.get("passages", []))
    if node == "classify":
        following: Step = "lookup" if route_after_classify(state) == "lookup" else "retrieve"
        return [ResearchStatus("classify", CLASSIFIED, following)]
    if node == "retrieve":
        return [ResearchStatus("retrieve", SEARCHED.format(found=found), "grade", found=found)]
    if node == "grade":
        return grade_progress(state, change, settings, found)
    if node == "rewrite":
        return [ResearchStatus("rewrite", SEARCHED_AGAIN, "retrieve")]
    return []


def grade_progress(
    state: MeshState, change: StateUpdate, settings: Settings, found: int
) -> list[ResearchStatus]:
    """Return the grade step, and the discovery step when the grader delegated to Discovery."""
    kept = len(state.get("relevant", []))
    following = route_after_grade(state, settings.agent_max_rewrites)
    text = CHECKED.format(kept=kept, found=found)
    if "discoveries" not in change:
        return [ResearchStatus("grade", text, following, found=found, kept=kept)]
    added = len(state.get("pending_papers", []))
    noun = "paper" if added == 1 else "papers"
    found_text = DISCOVERED.format(added=added, noun=noun) if added else NOTHING_NEW
    return [
        ResearchStatus("grade", text, "discover", found=found, kept=kept),
        ResearchStatus("discover", found_text, following),
    ]


async def answer_research_question(
    graph: MeshGraph, question: str, collection_id: UUID, settings: Settings
) -> tuple[str, CitedAnswer]:
    """Run one question through the research graph; return its trace ID and answer."""
    async for event in stream_research(graph, question, collection_id, settings):
        if isinstance(event, ResearchDone):
            return event.trace_id, event.answer
    raise AssertionError("a research run always ends with ResearchDone")


def limited_answer(
    cap: str, state: MeshState, settings: Settings, intro: str = LIMIT_WITH_PASSAGES
) -> CitedAnswer:
    """Answer a run a cap stopped: quote the passages that passed grading, or name the cap.

    `intro` is the sentence above the quoted passages; it may use `{cap}`.
    """
    relevant = state.get("relevant", [])
    if not relevant:
        return CitedAnswer(text=LIMIT_REACHED.format(cap=cap), citations=[], limited_by=cap)
    quoted = cited_answer(
        relevant, settings.agent_answer_max_passages, settings.agent_answer_snippet_chars
    )
    text = f"{intro.format(cap=cap)}\n\n{quoted.text}"
    return CitedAnswer(text=text, citations=quoted.citations, limited_by=cap)
