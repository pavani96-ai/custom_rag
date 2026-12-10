"""Fetch recent arXiv papers and ingest them: `make ingest` runs this inside Docker.

Lists the papers a category updated in the lookback window (at most MAX_PAPERS_PER_RUN, or
--limit), skips those the registry already holds, then hands each to the ingestion worker and
records its outcome. The daily Celery task (`agents/scheduler.py`) calls the same `run`.
Prints the run as JSON on stdout; logs go to stderr. Exits 1 when arXiv cannot be listed or any
paper did not finish as ingested or duplicate, and 2 when no collection is given.
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import structlog
from opentelemetry import trace

from agents.papers.arxiv.factory import build_arxiv_client
from agents.papers.arxiv.feed import ArxivError
from agents.papers.ingestion import IngestOutcome, ingest_papers
from agents.papers.registry import PaperRegistry, not_ingested
from agents.retrieval.factory import build_rag_client
from app.config.settings import Settings, get_settings
from app.observability.logs import configure_logging
from app.observability.tracing import configure_tracing, current_trace_id

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)

OK_STATUSES = {"ingested", "duplicate"}


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Read the collection, category, window, and paper cap."""
    parser = argparse.ArgumentParser(description="Ingest recent arXiv papers into the RAG.")
    parser.add_argument("--collection-id", type=UUID, default=None)
    parser.add_argument("--category", default=None, help="default: the first ARXIV_CATEGORIES")
    parser.add_argument("--days", type=int, default=None, help="default: ARXIV_LOOKBACK_DAYS")
    parser.add_argument(
        "--limit", type=int, default=None, help="at most MAX_PAPERS_PER_RUN (the default)"
    )
    return parser.parse_args(argv)


async def run(
    collection_id: UUID, category: str, since: datetime, limit: int, settings: Settings
) -> list[IngestOutcome]:
    """List the category's recent papers, ingest those not in the registry, record each outcome."""
    rag = build_rag_client(settings)
    arxiv = build_arxiv_client(settings)
    try:
        with tracer.start_as_current_span("ingest_run"):
            request_id = current_trace_id() or uuid4().hex
            listed = await arxiv.recent_papers(category, since, limit)
            async with await PaperRegistry.connect(settings) as registry:
                papers = not_ingested(listed, await registry.held())
                logger.info("ingest_run_listed", listed=len(listed), new=len(papers))
                outcomes = await ingest_papers(
                    rag, arxiv, collection_id, papers, settings, request_id
                )
                await registry.record(outcomes, collection_id)
            return outcomes
    finally:
        await rag.aclose()
        await arxiv.aclose()


def main(argv: list[str] | None = None) -> int:
    """Run the command and return its exit code."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()
    configure_logging(settings.log_level, stream=sys.stderr)
    configure_tracing("agents-ingest")
    collection_id = args.collection_id or settings.rag_collection_id
    if collection_id is None:
        sys.stderr.write("Give --collection-id or set RAG_COLLECTION_ID.\n")
        return 2
    category = args.category or settings.arxiv_categories[0]
    days = args.days or settings.arxiv_lookback_days
    limit = min(args.limit or settings.max_papers_per_run, settings.max_papers_per_run)
    since = datetime.now(UTC) - timedelta(days=days)
    try:
        outcomes = asyncio.run(run(collection_id, category, since, limit, settings))
    except ArxivError as exc:
        logger.error("ingest_run_failed", error=str(exc))
        sys.stderr.write(f"{exc}\n")
        return 1
    result = {"category": category, "outcomes": [o.model_dump(mode="json") for o in outcomes]}
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0 if all(o.status in OK_STATUSES for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
