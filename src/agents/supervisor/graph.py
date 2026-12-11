"""The first QueryMesh graph: retrieve passages from the RAG, then cite them (milestone 1).

The `cite` node quotes the top passages with numbered citations. The grader and synthesizer
replace it in milestone 3. In 4 the RAG call can move behind this repo's MCP server
(src/app/mcp), which already serves `search` and `ask`.
"""

from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from opentelemetry import trace

from agents.exceptions import BudgetExceededError
from agents.middleware.limits import Limits
from agents.middleware.node import StateUpdate, guarded_node
from agents.retrieval.client import RagClient
from agents.retrieval.models import Passage
from agents.supervisor.state import Citation, CitedAnswer, MeshState
from app.config.settings import Settings
from app.observability.tracing import current_trace_id

NO_PASSAGES = "No passages in this collection match the question."
LIMIT_REACHED = "This question reached its {cap} limit before an answer was ready."

tracer = trace.get_tracer(__name__)

MeshGraph = CompiledStateGraph[MeshState, None, MeshState, MeshState]


def build_graph(rag: RagClient, settings: Settings) -> MeshGraph:
    """Compile the retrieve -> cite graph over the given RAG client."""
    limits = Limits.from_settings(settings)

    @guarded_node("retrieve", limits)
    async def retrieve(state: MeshState) -> StateUpdate:
        """Fetch ranked passages for the question from the RAG."""
        passages = await rag.search(
            state["collection_id"], state["question"], settings.rag_search_top_k, state["trace_id"]
        )
        return {"passages": passages, "tool_calls": state.get("tool_calls", 0) + 1}

    @guarded_node("cite", limits)
    async def cite(state: MeshState) -> StateUpdate:
        """Quote the top passages with numbered citations."""
        answer = cited_answer(
            state.get("passages", []), settings.agent_answer_max_passages,
            settings.agent_answer_snippet_chars,
        )
        return {"answer": answer}

    graph = StateGraph(MeshState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("cite", cite)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "cite")
    graph.add_edge("cite", END)
    return graph.compile()


async def answer_question(
    graph: MeshGraph, question: str, collection_id: UUID
) -> tuple[str, CitedAnswer]:
    """Run one question through the graph in its own trace; return the trace ID and answer."""
    with tracer.start_as_current_span("question"):
        trace_id = current_trace_id() or uuid4().hex
        state: MeshState = {
            "question": question,
            "collection_id": collection_id,
            "trace_id": trace_id,
        }
        try:
            result = await graph.ainvoke(state)
        except BudgetExceededError as exc:
            limited = CitedAnswer(
                text=LIMIT_REACHED.format(cap=exc.cap), citations=[], limited_by=exc.cap
            )
            return trace_id, limited
    answer: CitedAnswer = result["answer"]
    return trace_id, answer


def cited_answer(passages: list[Passage], max_passages: int, snippet_chars: int) -> CitedAnswer:
    """Quote the top passages, each with a numbered citation to its file and page."""
    chosen = passages[:max_passages]
    if not chosen:
        return CitedAnswer(text=NO_PASSAGES, citations=[])
    quotes = [f"[{n}] {snippet(p.text, snippet_chars)}" for n, p in enumerate(chosen, start=1)]
    citations = [citation(n, p) for n, p in enumerate(chosen, start=1)]
    return CitedAnswer(text="\n\n".join(quotes), citations=citations)


def citation(marker: int, passage: Passage) -> Citation:
    """Return the citation for one quoted passage."""
    return Citation(
        marker=marker,
        chunk_id=passage.chunk_id,
        document_id=passage.document_id,
        filename=passage.filename,
        page=passage.page,
    )


def snippet(text: str, max_chars: int) -> str:
    """Collapse whitespace and cut the text at a word boundary, marking a cut with '…'."""
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    cut = flat[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}…"
