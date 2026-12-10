"""The ingestion worker (milestone 2): put arXiv papers into the RAG and wait until each is indexed.

For each paper, in order: download its PDF (the arXiv client waits 3 s between requests), upload
it, queue indexing, then check the ingest job until it succeeds, fails, or
AGENT_INGEST_TIMEOUT_SECONDS pass. A paper that fails is recorded with its error and the next
one still runs. The RAG answers the same bytes with "duplicate", so a rerun queues nothing twice.

This is a worker, not a graph: the supervisor of milestone 4 registers it as a node and the
Celery beat task `arxiv_daily` calls it. The registry of ingested papers is not decided yet
(docs/plan.md, milestone 2); the outcomes returned here are what it will record.
"""

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Literal
from uuid import UUID

import structlog
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict

from agents.papers.arxiv.client import ArxivClient
from agents.papers.arxiv.feed import ArxivError
from agents.papers.arxiv.models import ArxivPaper
from agents.retrieval.client import RagClient, RagError
from app.config.settings import Settings

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)

# How one paper's ingestion ended: indexed, already indexed (same bytes), or why it did not.
IngestStatus = Literal["ingested", "duplicate", "failed", "timeout"]
_STATUSES: tuple[IngestStatus, ...] = ("ingested", "duplicate", "failed", "timeout")

JOB_FAILED = "The ingest job failed."
JOB_TIMED_OUT = "The ingest job did not finish within {seconds:g} s."

Sleep = Callable[[float], Awaitable[None]]


class IngestOutcome(BaseModel):
    """The result of ingesting one paper. error is a safe message (RAG or arXiv text only)."""

    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    version: int
    status: IngestStatus
    document_id: UUID | None = None
    job_id: UUID | None = None
    error: str | None = None


async def ingest_papers(
    rag: RagClient, arxiv: ArxivClient, collection_id: UUID, papers: list[ArxivPaper],
    settings: Settings, request_id: str, sleep: Sleep = asyncio.sleep,
) -> list[IngestOutcome]:
    """Ingest the papers one after another; return one outcome per paper, in order."""
    outcomes = [
        await ingest_paper(rag, arxiv, collection_id, paper, settings, request_id, sleep)
        for paper in papers
    ]
    counts = {status: sum(o.status == status for o in outcomes) for status in _STATUSES}
    logger.info("ingestion_finished", papers=len(papers), **counts)
    return outcomes


async def ingest_paper(
    rag: RagClient, arxiv: ArxivClient, collection_id: UUID, paper: ArxivPaper,
    settings: Settings, request_id: str, sleep: Sleep = asyncio.sleep,
) -> IngestOutcome:
    """Download, upload, and index one paper; a failure is returned, never raised."""
    with tracer.start_as_current_span("ingest.paper") as span:
        span.set_attribute("arxiv.id", paper.versioned_id)
        outcome = await _ingest(rag, arxiv, collection_id, paper, settings, request_id, sleep)
        span.set_attribute("ingest.status", outcome.status)
    logger.info("paper_ingested", arxiv_id=paper.versioned_id, status=outcome.status)
    return outcome


async def _ingest(
    rag: RagClient, arxiv: ArxivClient, collection_id: UUID, paper: ArxivPaper,
    settings: Settings, request_id: str, sleep: Sleep,
) -> IngestOutcome:
    """Run the four steps; the first arXiv or RAG error ends the paper as failed."""
    try:
        pdf = await arxiv.download_pdf(paper)
        upload_id = await rag.upload_pdf(collection_id, paper.filename, pdf, request_id)
        queued = await rag.ingest(collection_id, upload_id, paper.filename, request_id)
    except (ArxivError, RagError) as exc:
        return _outcome(paper, "failed", error=str(exc))
    if queued.status == "duplicate":
        return _outcome(paper, "duplicate", queued.document_id, queued.job_id)
    return await _wait_for_job(
        rag, collection_id, paper, queued.document_id, queued.job_id, settings, request_id, sleep
    )


async def _wait_for_job(
    rag: RagClient, collection_id: UUID, paper: ArxivPaper, document_id: UUID, job_id: UUID,
    settings: Settings, request_id: str, sleep: Sleep,
) -> IngestOutcome:
    """Check the job every poll interval until it ends or the timeout is used up."""
    poll = settings.agent_ingest_poll_seconds
    checks = max(1, math.ceil(settings.agent_ingest_timeout_seconds / poll))
    for _ in range(checks):
        try:
            job = await rag.get_job(collection_id, job_id, request_id)
        except RagError as exc:
            return _outcome(paper, "failed", document_id, job_id, str(exc))
        if job.status == "succeeded":
            return _outcome(paper, "ingested", document_id, job_id)
        if job.status == "failed":
            return _outcome(paper, "failed", document_id, job_id, job.error_message or JOB_FAILED)
        await sleep(poll)
    message = JOB_TIMED_OUT.format(seconds=settings.agent_ingest_timeout_seconds)
    return _outcome(paper, "timeout", document_id, job_id, message)


def _outcome(
    paper: ArxivPaper, status: IngestStatus, document_id: UUID | None = None,
    job_id: UUID | None = None, error: str | None = None,
) -> IngestOutcome:
    """Build the outcome for one paper."""
    return IngestOutcome(
        arxiv_id=paper.arxiv_id, version=paper.version, status=status, document_id=document_id,
        job_id=job_id, error=error,
    )

