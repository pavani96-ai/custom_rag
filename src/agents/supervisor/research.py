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
titles queued. With AGENT_LOOKUP_ROUTE on (the default), a first step classifies the question:
a simple lookup or a summary goes straight to the RAG's own answer, a multihop question runs
the loop with a checked search, the rest runs the loop, and a question that is not about the
papers at all (off_topic, including a request for harm) is refused after that one call, with no
search; a question that only asks which papers
exist is answered from the document list.

The run does not wait for queued papers (owner, 2026-12-10: ingesting while the user waited
took minutes): it writes no answer from the passages it has. The answer is a notice that the
answer is not in the collection and the named papers are being added, and the titles are in
`CitedAnswer.pending_papers`, so the user can ask again once they are in (owner, 2026-12-11).
The caps of `guarded_node` and LangGraph's recursion limit end every run; a run stopped by a
cap answers with the passages that passed grading and says so.
"""

import time
from collections.abc import AsyncIterator
from functools import partial
from typing import Literal
from uuid import UUID, uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from opentelemetry import trace

from agents.exceptions import BudgetExceededError, ModelOutputError, RagError, WorkerError
from agents.llm import prompts
from agents.llm.schemas import ResearchModels
from agents.middleware.limits import Limits
from agents.middleware.node import StateUpdate, guarded_node
from agents.papers.discovery import Discovery
from agents.retrieval.client import RagClient
from agents.retrieval.models import Answer, DocumentOut, Passage
from agents.screening.chat_patterns import is_catalog_question
from agents.screening.screen import screen_question
from agents.supervisor.graph import LIMIT_REACHED, NO_PASSAGES, MeshGraph, cited_answer
from agents.supervisor.schemas import ResearchDone, ResearchEvent, ResearchStatus
from agents.supervisor.state import Citation, CitedAnswer, MeshState, Route, Turn
from agents.workers import contracts
from agents.workers.runtime import Caller
from agents.workers.wiring import build_local_mesh
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_agent_question
from app.observability.tracing import current_trace_id

tracer = trace.get_tracer(__name__)
logger = get_logger(__name__)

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


def route_at_entry(
    state: MeshState, lookup_route: bool
) -> Literal["condense", "catalog", "classify", "retrieve"]:
    """Make a follow-up stand on its own first when the conversation has a history."""
    if state.get("history") or state.get("summary"):
        return "condense"
    return route_at_start(state, lookup_route)


def fresh_input(
    question: str, collection_id: UUID, trace_id: str, owner: str | None = None
) -> MeshState:
    """Return the input of one question: every per-question field starts over.

    The conversation is one thread, so the saved state of the last question is still there when
    the next one starts; only `history`, `summary` and `owner` are meant to carry over.
    """
    return {
        "question": question, "asked": question, "collection_id": collection_id,
        "owner": owner or "",
        "trace_id": trace_id, "passages": [], "relevant": [], "queries": [], "steps": 0,
        "tool_calls": 0, "cost_usd": 0.0, "rewrites": 0, "discoveries": 0, "pending_papers": [],
        "missing": "",
    }


def with_turn(state: MeshState, settings: Settings) -> list[Turn]:
    """Return the history plus the question just answered, its answer cut for storage."""
    answer = state["answer"].text[:settings.agent_history_answer_chars]
    turn = Turn(question=state.get("asked", state["question"]), answer=answer)
    return [*state.get("history", []), turn]


# Routes the RAG answers itself, with its own router (a summary reads the whole paper).
ANSWERED_BY_RAG: frozenset[Route] = frozenset({"lookup", "summary"})


def route_after_classify(state: MeshState) -> Literal["lookup", "retrieve", "off_topic"]:
    """Refuse an off-topic question; send a lookup or a summary to the RAG; the rest to the loop."""
    route = state.get("route")
    if route == "off_topic":
        return "off_topic"
    return "lookup" if route in ANSWERED_BY_RAG else "retrieve"


def catalog_text(documents: list[DocumentOut]) -> str:
    """Write the document list: ready files by name (each once), then a count of the others."""
    ready = sorted({doc.filename for doc in documents if doc.status == "ready"})
    others = len({doc.filename for doc in documents} - set(ready))
    lines = []
    if ready:
        noun = plural("document", len(ready))
        header = prompts.CATALOG_HEADER.format(count=len(ready), noun=noun)
        lines.append(header)
        lines += [f"- {name}" for name in ready[:prompts.CATALOG_LISTED]]
    else:
        lines.append(prompts.CATALOG_EMPTY)
    if len(ready) > prompts.CATALOG_LISTED:
        lines.append(prompts.CATALOG_MORE.format(more=len(ready) - prompts.CATALOG_LISTED))
    if others:
        lines.append(prompts.CATALOG_UNREADY.format(count=others, noun=plural("document", others)))
    return "\n".join(lines)


def papers_queued_answer(papers: list[str]) -> CitedAnswer:
    """Return the notice that the answer is not in the passages and papers are being added.

    `papers` are the labels Discovery made (title, arXiv ID, link); each shows on its own line so
    the user can check what was added.
    """
    lines = "\n".join(prompts.PAPER_LINE.format(label=label) for label in papers)
    text = prompts.PAPERS_QUEUED.format(
        count=len(papers), noun=plural("paper", len(papers)), papers=lines
    )
    return CitedAnswer(text=text, citations=[], limited_by="papers", pending_papers=papers)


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


def budget_of(state: MeshState, settings: Settings) -> contracts.Budget:
    """Return what the question has left of its tool-call and cost caps (passed to a worker)."""
    return contracts.Budget(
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
    rag: RagClient, settings: Settings, models: ResearchModels, discovery: Discovery | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> MeshGraph:
    """Compile the supervisor over workers that run in this process (the CLI, evals, tests).

    Without discovery the grader is told it cannot delegate and the loop only rewrites.
    """
    mesh = build_local_mesh(rag, settings, models, discovery)
    return build_supervisor_graph(
        mesh, settings, can_discover=discovery is not None, checkpointer=checkpointer
    )


def build_supervisor_graph(
    mesh: Caller, settings: Settings, can_discover: bool,
    checkpointer: BaseCheckpointSaver | None = None,
) -> MeshGraph:
    """Compile the supervisor graph over a mesh of workers (local or remote).

    With a checkpointer the graph saves its state after every step under the run's thread ID.
    """
    limits = Limits.from_settings(settings)

    @guarded_node("classify", limits)
    async def classify(state: MeshState) -> StateUpdate:
        """Ask the grader whether the question is a simple lookup or needs the research loop."""
        task = contracts.ClassifyTask(budget=budget_of(state, settings), question=state["question"])
        report = await mesh.call(contracts.CLASSIFY, task)
        return {"route": report.route, "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd}

    @guarded_node("off_topic", limits)
    async def off_topic(state: MeshState) -> StateUpdate:
        """Refuse a question that is not about the papers: no search, no model call."""
        return {"answer": CitedAnswer(
            text=prompts.OFF_TOPIC_ANSWER, citations=[], limited_by="not_research"
        )}

    @guarded_node("lookup", limits)
    async def lookup(state: MeshState) -> StateUpdate:
        """Answer a simple lookup with the RAG's own routed, cited answer."""
        task = contracts.AskTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            question=state["question"],
        )
        report = await mesh.call(contracts.ASK, task)
        assert report.answer is not None  # a report without an error always has its answer
        return {
            "answer": lookup_answer(report.answer),
            "tool_calls": state.get("tool_calls", 0) + 1,
        }

    @guarded_node("retrieve", limits)
    async def retrieve(state: MeshState) -> StateUpdate:
        """Search the RAG with the current query and add what is new to the passages."""
        task = contracts.SearchTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            query=current_query(state), top_k=settings.rag_search_top_k,
            multihop=state.get("route") == "multihop",
        )
        report = await mesh.call(contracts.SEARCH, task)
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
        task = contracts.GradeTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"],
            question=state["question"], passages=state.get("passages", []),
            can_discover=can_discover and discoveries < settings.agent_max_discoveries,
        )
        try:
            report = await mesh.call(contracts.GRADE, task)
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
        task = contracts.RewriteTask(
            budget=budget_of(state, settings), question=state["question"], tried=tried,
            missing=state.get("missing", ""),
        )
        report = await mesh.call(contracts.REWRITE, task)
        return {
            "queries": [*tried, report.query], "rewrites": state.get("rewrites", 0) + 1,
            "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd,
        }

    @guarded_node("synthesize", limits)
    async def synthesize(state: MeshState) -> StateUpdate:
        """Write the answer from the kept passages, or say there is nothing to answer from.

        When Discovery queued papers the passages do not hold the answer: the answer is only the
        notice to ask again once the papers are indexed, with no model call.
        """
        if state.get("pending_papers"):
            return {"answer": papers_queued_answer(state["pending_papers"])}
        relevant = state.get("relevant", [])
        if not relevant:
            return {"answer": CitedAnswer(text=NO_PASSAGES, citations=[])}
        missing = state.get("missing", "") if state.get("decision") == "rewrite" else ""
        task = contracts.WriteTask(
            budget=budget_of(state, settings), question=state["question"], passages=relevant,
            missing=missing,
        )
        report = await mesh.call(contracts.WRITE, task)
        if report.outcome == "citation_rejected":
            rejected = CitedAnswer(
                text=prompts.CITATION_REJECTED, citations=[], limited_by="citations"
            )
            return {"answer": rejected}
        if report.outcome == "unusable" or report.answer is None:
            return {"answer": limited_answer("answer", state, settings, prompts.ANSWER_FAILED)}
        answer = report.answer.model_copy(update={"limited_by": "rewrites" if missing else None})
        return {"answer": answer, "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd}

    @guarded_node("catalog", limits)
    async def catalog(state: MeshState) -> StateUpdate:
        """Answer "which papers do you have" from the document list: no search, no model call."""
        task = contracts.ListTask(
            budget=budget_of(state, settings), collection_id=state["collection_id"]
        )
        report = await mesh.call(contracts.LIST_PAPERS, task)
        return {"answer": CitedAnswer(text=catalog_text(report.documents), citations=[])}

    @guarded_node("condense", limits)
    async def condense(state: MeshState) -> StateUpdate:
        """Rewrite a follow-up as a standalone question; on a failed call keep it as typed."""
        task = contracts.CondenseTask(
            budget=budget_of(state, settings), question=state["question"],
            summary=state.get("summary", ""), turns=state.get("history", []),
        )
        try:
            report = await mesh.call(contracts.CONDENSE, task)
        except (ModelOutputError, WorkerError) as exc:
            logger.warning("condense_failed", error=type(exc).__name__)
            return {}
        return {
            "question": report.question, "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd,
        }

    @guarded_node("remember", limits, capped=False)
    async def remember(state: MeshState) -> StateUpdate:
        """Add the finished turn to the conversation; fold the oldest into the summary.

        Only the last AGENT_HISTORY_TURNS turns stay word for word. If the summary call fails the
        turns are all kept and the next question tries again.
        """
        keep = settings.agent_history_turns
        if keep == 0 or "answer" not in state:
            return {}
        turns = with_turn(state, settings)
        if len(turns) <= keep:
            return {"history": turns}
        task = contracts.SummarizeTask(
            budget=budget_of(state, settings), summary=state.get("summary", ""),
            turns=turns[:-keep],
        )
        try:
            report = await mesh.call(contracts.SUMMARIZE, task)
        except (BudgetExceededError, ModelOutputError, WorkerError) as exc:
            logger.warning("history_summary_failed", error=type(exc).__name__)
            return {"history": turns}
        return {
            "history": turns[-keep:], "summary": report.summary,
            "cost_usd": state.get("cost_usd", 0.0) + report.cost_usd,
        }

    graph = StateGraph(MeshState)
    graph.add_node("condense", condense)
    graph.add_node("remember", remember)
    graph.add_node("catalog", catalog)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("synthesize", synthesize)
    if settings.agent_lookup_route:
        graph.add_node("classify", classify)
        graph.add_node("lookup", lookup)
        graph.add_node("off_topic", off_topic)
        graph.add_conditional_edges(
            "classify", route_after_classify,
            {"lookup": "lookup", "retrieve": "retrieve", "off_topic": "off_topic"},
        )
        graph.add_edge("lookup", "remember")
        graph.add_edge("off_topic", "remember")
    entries = (
        {"catalog": "catalog", "classify": "classify", "retrieve": "retrieve"}
        if settings.agent_lookup_route else {"catalog": "catalog", "retrieve": "retrieve"}
    )
    graph.add_conditional_edges(
        START, partial(route_at_entry, lookup_route=settings.agent_lookup_route),
        {"condense": "condense", **entries},
    )
    graph.add_conditional_edges(
        "condense", partial(route_at_start, lookup_route=settings.agent_lookup_route), entries
    )
    graph.add_edge("catalog", "remember")
    graph.add_edge("remember", END)
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", partial(route_after_grade, max_rewrites=settings.agent_max_rewrites),
        {"rewrite": "rewrite", "synthesize": "synthesize"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("synthesize", "remember")
    return graph.compile(checkpointer=checkpointer)


def thread_config(thread_id: str, settings: Settings | None = None) -> dict:
    """Return the LangGraph config that names the thread (and the recursion backstop)."""
    config: dict = {"configurable": {"thread_id": thread_id}}
    if settings is not None:
        config["recursion_limit"] = settings.agent_recursion_limit
    return config


async def saved_values(graph: MeshGraph, conversation_id: UUID | None) -> dict:
    """Return the state a conversation's thread holds ({} with no checkpointer or no history)."""
    if conversation_id is None or graph.checkpointer is None:
        return {}
    saved = await graph.aget_state(thread_config(str(conversation_id)))
    return dict(saved.values or {})


async def has_history(graph: MeshGraph, conversation_id: UUID | None) -> bool:
    """True when the conversation already has turns or a summary to carry into the next question."""
    values = await saved_values(graph, conversation_id)
    return bool(values.get("history") or values.get("summary"))


async def pick_thread(
    graph: MeshGraph, conversation_id: UUID | None, collection_id: UUID, trace_id: str
) -> str:
    """Return the thread to run on: the conversation's, unless it belongs to another collection.

    The conversation ID comes from the caller, so a thread that last answered over a different
    collection is not reused: the question starts a thread of its own and sees none of it.
    """
    if conversation_id is None or graph.checkpointer is None:
        return trace_id
    previous = (await saved_values(graph, conversation_id)).get("collection_id")
    return trace_id if previous not in (None, collection_id) else str(conversation_id)


async def resolve_conversation(
    graph: MeshGraph, conversation_id: UUID | None, owner: str | None
) -> UUID:
    """Return the conversation to use: the caller's own, or a new one.

    A new conversation is started when none is given or when the given ID belongs to another
    user (the same answer for both, so an ID never shows whether it exists). With no owner (the
    CLI and evals) the ID is used as given.
    """
    if conversation_id is None:
        return uuid4()
    saved = (await saved_values(graph, conversation_id)).get("owner", "")
    return uuid4() if owner and saved and saved != owner else conversation_id


async def record_cached_turn(
    graph: MeshGraph, conversation_id: UUID | None, collection_id: UUID, question: str,
    answer: CitedAnswer, settings: Settings, owner: str | None = None,
) -> None:
    """Add a turn the answer cache served to the conversation, as the `remember` node would.

    The turn is added without a summary call; the next question that runs folds any overflow.
    """
    if conversation_id is None or graph.checkpointer is None or settings.agent_history_turns == 0:
        return
    values = await saved_values(graph, conversation_id)
    state: MeshState = {
        "question": question, "collection_id": collection_id, "trace_id": "", "answer": answer,
        "history": values.get("history", []),
    }
    update = {
        "collection_id": collection_id, "history": with_turn(state, settings),
        "owner": owner or values.get("owner", ""),
    }
    await graph.aupdate_state(thread_config(str(conversation_id)), update, as_node="remember")


async def record_failed_turn(
    graph: MeshGraph, conversation_id: UUID, collection_id: UUID, question: str, error: Exception,
    settings: Settings, owner: str | None = None,
) -> None:
    """Add a question that failed to the conversation, so a follow-up like "try again" has it.

    The turn's answer is a fixed note naming the error type, never the error's text. Recording
    is best effort: if the saver is down too, the original error is still the one raised.
    """
    note = CitedAnswer(text=prompts.FAILED_TURN.format(error=type(error).__name__), citations=[])
    try:
        await record_cached_turn(
            graph, conversation_id, collection_id, question, note, settings, owner
        )
    except Exception as exc:  # the question's own error is the one to report
        logger.warning("failed_turn_not_recorded", error=type(exc).__name__)


async def stream_research(
    graph: MeshGraph, question: str, collection_id: UUID, settings: Settings,
    conversation_id: UUID | None = None, owner: str | None = None,
) -> AsyncIterator[ResearchEvent]:
    """Run one question through the research graph in its own trace, yielding progress.

    One ResearchStatus per finished step, then one ResearchDone. A cap or the recursion limit
    ends the run with what passed grading so far. A question that fails with an error is added to
    the conversation as a failed turn before the error is raised (not one the RAG refused for the
    token, such as an expired sign-in: the user asks again after signing in). With a conversation
    ID (and a checkpointer) the run continues that conversation's thread, so earlier turns can
    make a follow-up stand alone.
    """
    started = time.perf_counter()
    with tracer.start_as_current_span("question"):
        trace_id = current_trace_id() or uuid4().hex
        if settings.agent_injection_screen and (category := await screen_question(question)):
            logger.info("question_blocked", category=category)
            reply = prompts.CHAT_REPLIES.get(category)
            limit = "not_research" if reply else "blocked"
            blocked = CitedAnswer(
                text=reply or prompts.INJECTION_BLOCKED, citations=[], limited_by=limit
            )
            record_agent_question(limit, _elapsed_ms(started), 0)
            yield ResearchDone(trace_id, blocked, [])
            return
        state = fresh_input(question, collection_id, trace_id, owner)
        first: prompts.Step = "classify" if settings.agent_lookup_route else "retrieve"
        yield ResearchStatus("start", prompts.STARTED, first)
        thread = await pick_thread(graph, conversation_id, collection_id, trace_id)
        config = thread_config(thread, settings)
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
        except (RagError, ModelOutputError, WorkerError) as exc:
            refused = isinstance(exc, RagError) and exc.status_code in prompts.REFUSED_STATUSES
            if conversation_id is not None and thread == str(conversation_id) and not refused:
                await record_failed_turn(
                    graph, conversation_id, collection_id, question, exc, settings, owner
                )
            raise
    answer = answer.model_copy(update={"pending_papers": state.get("pending_papers", [])})
    outcome = answer.limited_by or "answered"
    record_agent_question(outcome, _elapsed_ms(started), state.get("steps", 0))
    yield ResearchDone(
        trace_id, answer, state.get("relevant", []), state.get("steps", 0),
        state.get("cost_usd", 0.0),
    )


def _elapsed_ms(started: float) -> float:
    """Return the milliseconds since `started` (a `time.perf_counter()` reading)."""
    return (time.perf_counter() - started) * 1000


def progress_after(
    node: str, state: MeshState, change: StateUpdate, settings: Settings
) -> list[ResearchStatus]:
    """Describe the steps a node just finished and which step runs next (none: the answer step).

    A grade that delegated to Discovery reports two steps: the grade, then the discovery it
    asked for (which the supervisor does not run itself).
    """
    found = len(state.get("passages", []))
    if node == "classify":
        following: prompts.Step = {
            "lookup": "lookup", "retrieve": "retrieve", "off_topic": "synthesize"
        }[route_after_classify(state)]
        return [ResearchStatus("classify", prompts.CLASSIFIED, following)]
    if node == "retrieve":
        text = prompts.SEARCHED.format(found=found)
        return [ResearchStatus("retrieve", text, "grade", found=found)]
    if node == "grade":
        return grade_progress(state, change, settings, found)
    if node == "rewrite":
        return [ResearchStatus("rewrite", prompts.SEARCHED_AGAIN, "retrieve")]
    return []


def grade_progress(
    state: MeshState, change: StateUpdate, settings: Settings, found: int
) -> list[ResearchStatus]:
    """Return the grade step, and the discovery step when the grader delegated to Discovery."""
    kept = len(state.get("relevant", []))
    following = route_after_grade(state, settings.agent_max_rewrites)
    text = prompts.CHECKED.format(kept=kept, found=found)
    if "discoveries" not in change:
        return [ResearchStatus("grade", text, following, found=found, kept=kept)]
    added = len(state.get("pending_papers", []))
    noun = "paper" if added == 1 else "papers"
    found_text = prompts.DISCOVERED.format(added=added, noun=noun) if added else prompts.NOTHING_NEW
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
    cap: str, state: MeshState, settings: Settings, intro: str = prompts.LIMIT_WITH_PASSAGES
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
