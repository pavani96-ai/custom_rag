"""Ask one question from the command line: `make ask Q="..."` runs this inside Docker.

Prints the answer as JSON on stdout; logs go to stderr. Runs the graded research graph
(retrieve, grade, rewrite or discover, answer). Exits 1 when the RAG or the model fails, with the
error message, and 2 when no collection is given.
"""

import argparse
import asyncio
import json
import sys
from uuid import UUID

from agents.exceptions import ModelOutputError, RagError
from agents.supervisor.research import answer_research_question, build_supervisor_graph
from agents.workers.wiring import build_mesh
from app.config.gemini import ModelNotConfiguredError
from app.config.settings import Settings, get_settings
from app.observability import tracing
from app.observability.logs import get_logger
from app.observability.metrics import install_usage_logging

logger = get_logger(__name__)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Read the question and an optional collection ID."""
    parser = argparse.ArgumentParser(description="Ask QueryMesh one question.")
    parser.add_argument("question")
    parser.add_argument("--collection-id", type=UUID, default=None)
    return parser.parse_args(argv)


async def run(question: str, collection_id: UUID, settings: Settings) -> dict[str, object]:
    """Answer the question and return the JSON-ready result."""
    setup = build_mesh(settings)
    metadata = {"collection_id": str(collection_id)}
    try:
        graph = build_supervisor_graph(setup.mesh, settings, setup.can_discover)
        with tracing.job_trace("ask", {"question": question}, metadata=metadata) as step:
            trace_id, answer = await answer_research_question(
                graph, question, collection_id, settings
            )
            step.finish({"answer": answer.text, "limited_by": answer.limited_by})
    finally:
        await setup.aclose()
    return {"trace_id": trace_id, "answer": answer.model_dump(mode="json")}


def main(argv: list[str] | None = None) -> int:
    """Run the command and return its exit code."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()
    tracing.configure_tracing("agents-cli")
    tracing.configure_langfuse(settings)
    install_usage_logging()
    collection_id = args.collection_id or settings.rag_collection_id
    if collection_id is None:
        sys.stderr.write("Give --collection-id or set RAG_COLLECTION_ID.\n")
        return 2
    try:
        result = asyncio.run(run(args.question, collection_id, settings))
    except RagError as exc:
        logger.error("question_failed", error=str(exc), status=exc.status_code)
        sys.stderr.write(f"{exc}\n")
        return 1
    except (ModelNotConfiguredError, ModelOutputError) as exc:
        logger.error("question_failed", error=type(exc).__name__)
        sys.stderr.write(f"{exc}\n")
        return 1
    finally:
        tracing.shutdown_langfuse()
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
