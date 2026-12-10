"""The graded research graph (milestone 3): retrieve, grade, rewrite, then write a cited answer.

    retrieve -> grade --enough--------------------> synthesize -> END
                  |  rewrite (at most AGENT_MAX_REWRITES)
                  +--> rewrite -> retrieve

Discovery (fetching papers that are not ingested yet) joins the loop in milestone 4. The caps
of `guarded_node` and LangGraph's recursion limit end every run; a run stopped by a cap answers
with the passages that passed grading and says so.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial
from typing import Literal
from uuid import UUID, uuid4

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from opentelemetry import trace

from agents.grading import grade_passages, rewrite_query
from agents.graph import LIMIT_REACHED, NO_PASSAGES, MeshGraph, cited_answer
from agents.llm.factory import ResearchModels
from agents.middleware.limits import BudgetExceededError, Limits
from agents.middleware.node import StateUpdate, guarded_node
from agents.prompts import CITATION_REJECTED, LIMIT_WITH_PASSAGES
from agents.retrieval.client import RagClient
from agents.retrieval.models import Passage
from agents.state import CitedAnswer, MeshState
from agents.synthesis import CitationError, write_answer
from app.config.settings import Settings
from app.observability.tracing import current_trace_id

tracer = trace.get_tracer(__name__)

NextStep = Literal["rewrite", "synthesize"]
Step = Literal["start", "retrieve", "grade", "rewrite", "synthesize"]

STARTED = "Starting the research run"
SEARCHED = "Searched: {found} passages"
CHECKED = "Checked: kept {kept} of {found}"
SEARCHED_AGAIN = "Searched again with a new question"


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
    """The end of a run: its trace, its answer, and the passages the grader kept."""

    trace_id: str
    answer: CitedAnswer
    relevant: list[Passage]


ResearchEvent = ResearchStatus | ResearchDone


def current_query(state: MeshState) -> str:
    """Return the query to search now: the last rewrite, or the question itself."""
    queries = state.get("queries")
    return queries[-1] if queries else state["question"]


def merge_passages(known: list[Passage], found: list[Passage]) -> list[Passage]:
    """Add the newly found passages after the known ones, skipping any chunk seen before."""
    seen = {p.chunk_id for p in known}
    return known + [p for p in found if p.chunk_id not in seen]


def route_after_grade(state: MeshState, max_rewrites: int) -> NextStep:
    """Rewrite while the grader says "not enough" and rewrites are left; otherwise answer."""
    wants_rewrite = state.get("decision") == "rewrite"
    return "rewrite" if wants_rewrite and state.get("rewrites", 0) < max_rewrites else "synthesize"


def build_research_graph(rag: RagClient, settings: Settings, models: ResearchModels) -> MeshGraph:
    """Compile the retrieve -> grade -> (rewrite -> retrieve)* -> synthesize graph."""
    limits = Limits.from_settings(settings)

    @guarded_node("retrieve", limits)
    async def retrieve(state: MeshState) -> StateUpdate:
        """Search the RAG with the current query and add what is new to the passages."""
        found = await rag.search(
            state["collection_id"], current_query(state), settings.rag_search_top_k,
            state["trace_id"],
        )
        return {
            "passages": merge_passages(state.get("passages", []), found),
            "tool_calls": state.get("tool_calls", 0) + 1,
        }

    @guarded_node("grade", limits)
    async def grade(state: MeshState) -> StateUpdate:
        """Keep the relevant passages and decide whether they are enough."""
        grading = await grade_passages(
            models.grader, state["question"], state.get("passages", []), settings
        )
        return {
            "relevant": grading.relevant, "missing": grading.missing,
            "decision": "enough" if grading.sufficient else "rewrite",
            "cost_usd": state.get("cost_usd", 0.0) + grading.cost_usd,
        }

    @guarded_node("rewrite", limits)
    async def rewrite(state: MeshState) -> StateUpdate:
        """Write a new query for what the passages did not cover."""
        tried = state.get("queries") or [state["question"]]
        query, cost = await rewrite_query(
            models.grader, state["question"], tried, state.get("missing", ""), settings
        )
        return {
            "queries": [*tried, query], "rewrites": state.get("rewrites", 0) + 1,
            "cost_usd": state.get("cost_usd", 0.0) + cost,
        }

    @guarded_node("synthesize", limits)
    async def synthesize(state: MeshState) -> StateUpdate:
        """Write the answer from the kept passages, or say there is nothing to answer from."""
        relevant = state.get("relevant", [])
        if not relevant:
            return {"answer": CitedAnswer(text=NO_PASSAGES, citations=[])}
        missing = state.get("missing", "") if state.get("decision") == "rewrite" else ""
        try:
            answer, cost = await write_answer(
                models.writer, state["question"], relevant, missing, settings
            )
        except CitationError:
            rejected = CitedAnswer(text=CITATION_REJECTED, citations=[], limited_by="citations")
            return {"answer": rejected}
        limited_by = "rewrites" if missing else None
        answer = answer.model_copy(update={"limited_by": limited_by})
        return {"answer": answer, "cost_usd": state.get("cost_usd", 0.0) + cost}

    graph = StateGraph(MeshState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "retrieve")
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
        state: MeshState = {
            "question": question, "collection_id": collection_id, "trace_id": trace_id,
        }
        yield ResearchStatus("start", STARTED, "retrieve")
        config = {"recursion_limit": settings.agent_recursion_limit}
        try:
            async for update in graph.astream(state, config, stream_mode="updates"):
                for node, change in update.items():
                    state = {**state, **change}
                    if (status := progress_after(node, state, settings)) is not None:
                        yield status
            answer = state["answer"]
        except BudgetExceededError as exc:
            answer = limited_answer(exc.cap, state, settings)
        except GraphRecursionError:
            answer = limited_answer("recursion", state, settings)
    yield ResearchDone(trace_id, answer, state.get("relevant", []))


def progress_after(node: str, state: MeshState, settings: Settings) -> ResearchStatus | None:
    """Describe the step that just finished and which step runs next (None: the answer step)."""
    found = len(state.get("passages", []))
    if node == "retrieve":
        return ResearchStatus("retrieve", SEARCHED.format(found=found), "grade", found=found)
    if node == "grade":
        kept = len(state.get("relevant", []))
        following = route_after_grade(state, settings.agent_max_rewrites)
        text = CHECKED.format(kept=kept, found=found)
        return ResearchStatus("grade", text, following, found=found, kept=kept)
    if node == "rewrite":
        return ResearchStatus("rewrite", SEARCHED_AGAIN, "retrieve")
    return None


async def answer_research_question(
    graph: MeshGraph, question: str, collection_id: UUID, settings: Settings
) -> tuple[str, CitedAnswer]:
    """Run one question through the research graph; return its trace ID and answer."""
    async for event in stream_research(graph, question, collection_id, settings):
        if isinstance(event, ResearchDone):
            return event.trace_id, event.answer
    raise AssertionError("a research run always ends with ResearchDone")


def limited_answer(cap: str, state: MeshState, settings: Settings) -> CitedAnswer:
    """Answer a run a cap stopped: quote the passages that passed grading, or name the cap."""
    relevant = state.get("relevant", [])
    if not relevant:
        return CitedAnswer(text=LIMIT_REACHED.format(cap=cap), citations=[], limited_by=cap)
    quoted = cited_answer(
        relevant, settings.agent_answer_max_passages, settings.agent_answer_snippet_chars
    )
    text = f"{LIMIT_WITH_PASSAGES.format(cap=cap)}\n\n{quoted.text}"
    return CitedAnswer(text=text, citations=quoted.citations, limited_by=cap)
