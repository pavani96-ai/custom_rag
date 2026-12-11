"""Run the agent eval question set in one mode: `make agent-eval` runs this inside Docker.

Modes (docs/plan.md, milestone 3): `direct` asks the RAG's own /ask, `loop` runs the graded
research graph without discovery, `discovery` runs it with discovery, `mesh` runs the same graph
as the gateway does, with its steps on the worker services over MCP (they must be running:
`make research-up`; no discovery, so it adds no papers). Questions run one at a time so latency
is not skewed. Prints the report as JSON on stdout; logs go to stderr. A row
that fails keeps its error and the run goes on. Grading is done by hand afterwards
(`agents.evaluation.eval_report`). Discovery adds papers to the collection, so run it last.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from agents.exceptions import RagError
from agents.llm.factory import build_models
from agents.llm.prompts import MARKER, MODES, Row
from agents.llm.schemas import ResearchModels
from agents.papers.discovery import Discovery, build_discovery
from agents.retrieval.client import RagClient
from agents.retrieval.factory import build_rag_client
from agents.supervisor.graph import MeshGraph
from agents.supervisor.research import build_research_graph, build_supervisor_graph, stream_research
from agents.supervisor.schemas import ResearchDone
from agents.workers.transport.mcp_client import RemoteMesh
from app.config.settings import Settings, get_settings
from app.observability import tracing
from app.observability.logs import get_logger
from app.observability.metrics import install_usage_logging

logger = get_logger(__name__)



def parse_args(argv: list[str]) -> argparse.Namespace:
    """Read the question file, mode, collection, and an optional question limit."""
    parser = argparse.ArgumentParser(description="Run the QueryMesh agent eval in one mode.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--collection-id", type=UUID, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--ids", default=None, help="only these question IDs, comma-separated")
    return parser.parse_args(argv)


def markers_valid(text: str, sources: int) -> bool:
    """True when every [n] marker in the text points at one of the `sources` sources."""
    return all(1 <= int(n) <= sources for n in MARKER.findall(text))


def paper_recall(expected: list[str], cited: list[str]) -> float | None:
    """The share of the expected papers the answer cites (None when none are expected)."""
    return len(set(expected) & set(cited)) / len(set(expected)) if expected else None


async def run_direct(rag: RagClient, collection_id: UUID, item: Row) -> Row:
    """Answer with the RAG's /ask: its router, retrieval, and cited answer, no agent loop."""
    request_id = uuid4().hex
    answer = await rag.ask(collection_id, item["question"], request_id)
    cited = sorted({source.passage.filename for source in answer.sources})
    return {
        "trace_id": request_id, "answer": answer.answer, "route": answer.route,
        "cited_files": cited, "citations_valid": markers_valid(answer.answer, len(answer.sources)),
        "steps": 1, "cost_usd": 0.0, "limited_by": None,
    }


async def run_loop(
    graph: MeshGraph, settings: Settings, collection_id: UUID, item: Row
) -> Row:
    """Answer with the graded research graph and read the run's usage from its last event."""
    done: ResearchDone | None = None
    async for event in stream_research(graph, item["question"], collection_id, settings):
        if isinstance(event, ResearchDone):
            done = event
    assert done is not None, "a research run always ends with ResearchDone"
    cited = sorted({citation.filename for citation in done.answer.citations})
    return {
        "trace_id": done.trace_id, "answer": done.answer.text, "route": None,
        "cited_files": cited, "citations_valid": done.answer.limited_by != "citations",
        "kept_files": sorted({p.filename for p in done.relevant}), "steps": done.steps,
        "cost_usd": done.cost_usd, "limited_by": done.answer.limited_by,
        "pending_papers": done.answer.pending_papers,
    }


async def run_item(runner: Any, item: Row) -> Row:
    """Run one question: time it, add its recall, and keep an error instead of raising."""
    row: Row = {"id": item["id"], "kind": item["kind"]}
    started = time.perf_counter()
    try:
        row.update(await runner(item))
    except RagError as exc:
        row["error"] = f"RagError {exc.status_code}: {str(exc)[:160]}"
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the run
        row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    row["seconds"] = round(time.perf_counter() - started, 2)
    expected = [] if "error" in row else item.get("expected_files", [])
    row["paper_recall"] = paper_recall(expected, row.get("cited_files", []))
    return row


def build_eval_graph(
    mode: str, rag: RagClient, settings: Settings, discovery: Discovery | None
) -> MeshGraph:
    """Return the research graph for a loop mode: in this process, or on the worker services.

    `mesh` is the graph the gateway builds, over MCP to the five workers and without discovery
    (the grader is told it cannot delegate, so the run adds no papers to the collection).
    """
    if mode == "mesh":
        return build_supervisor_graph(RemoteMesh(settings), settings, can_discover=False)
    models: ResearchModels = build_models(settings)
    return build_research_graph(rag, settings, models, discovery)


async def run_all(
    items: list[Row], mode: str, collection_id: UUID, settings: Settings
) -> list[Row]:
    """Run every question in the mode, one after another, and return the rows."""
    rag = build_rag_client(settings)
    discovery: Discovery | None = build_discovery(settings) if mode == "discovery" else None
    try:
        if mode == "direct":
            async def runner(item: Row) -> Row:
                """Answer one question with /ask."""
                return await run_direct(rag, collection_id, item)
        else:
            graph = build_eval_graph(mode, rag, settings, discovery)

            async def runner(item: Row) -> Row:
                """Answer one question with the research graph."""
                return await run_loop(graph, settings, collection_id, item)
        rows = []
        for number, item in enumerate(items, start=1):
            rows.append(await run_item(runner, item))
            logger.info("agent_eval_row", mode=mode, n=number, of=len(items), id=item["id"])
        return rows
    finally:
        await rag.aclose()
        if discovery is not None:
            await discovery.aclose()


def main(argv: list[str] | None = None) -> int:
    """Run the eval and return the exit code (2 when no collection is given)."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()
    tracing.configure_tracing("agents-eval")
    tracing.configure_langfuse(settings)
    install_usage_logging()
    collection_id = args.collection_id or settings.rag_collection_id
    if collection_id is None:
        sys.stderr.write("Give --collection-id or set RAG_COLLECTION_ID.\n")
        return 2
    items = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.ids:
        items = [item for item in items if item["id"] in args.ids.split(",")]
    items = items[: args.limit]
    try:
        rows = asyncio.run(run_all(items, args.mode, collection_id, settings))
    finally:
        tracing.shutdown_langfuse()
    report = {"mode": args.mode, "collection_id": str(collection_id), "rows": rows}
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
