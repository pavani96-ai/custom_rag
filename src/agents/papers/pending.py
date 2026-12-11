"""Ingest the papers questions queued (2026-12-10): the background half of discovery.

Celery beat runs this every AGENT_QUEUE_POLL_SECONDS (`agents/scheduler.py`). It claims up to
AGENT_MAX_NEW_PAPERS queued papers from the registry, downloads and ingests each through the
ingestion worker, and records every outcome. A paper that fails is recorded with its error and
the next one still runs; a claim that is never finished (a crashed run) is taken again after
AGENT_QUEUE_STALE_SECONDS.
"""

from uuid import UUID, uuid4

from opentelemetry import trace

from agents.papers.arxiv.factory import build_arxiv_client
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.ingestion import ingest_papers
from agents.papers.registry import PaperRegistry
from agents.papers.schemas import IngestOutcome
from agents.retrieval.factory import build_rag_client
from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.tracing import current_trace_id

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


def by_collection(claimed: list[tuple[UUID, ArxivPaper]]) -> dict[UUID, list[ArxivPaper]]:
    """Group the claimed papers by the collection they go into, keeping their order."""
    groups: dict[UUID, list[ArxivPaper]] = {}
    for collection_id, paper in claimed:
        groups.setdefault(collection_id, []).append(paper)
    return groups


async def ingest_pending(settings: Settings) -> list[IngestOutcome]:
    """Claim the queued papers, ingest them, record each outcome, and return the outcomes."""
    async with await PaperRegistry.connect(settings) as registry:
        claimed = await registry.claim(
            settings.agent_max_new_papers, settings.agent_queue_stale_seconds
        )
        if not claimed:
            return []
        rag = build_rag_client(settings)
        arxiv = build_arxiv_client(settings)
        outcomes: list[IngestOutcome] = []
        try:
            with tracer.start_as_current_span("ingest_pending"):
                request_id = current_trace_id() or uuid4().hex
                for collection_id, papers in by_collection(claimed).items():
                    done = await ingest_papers(
                        rag, arxiv, collection_id, papers, settings, request_id
                    )
                    await registry.record(done, collection_id)
                    outcomes.extend(done)
        finally:
            await rag.aclose()
            await arxiv.aclose()
    logger.info("ingest_pending_finished", claimed=len(claimed), outcomes=len(outcomes))
    return outcomes
