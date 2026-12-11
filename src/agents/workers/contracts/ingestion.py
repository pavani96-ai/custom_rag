"""Ingestion skill: queue papers for background ingestion."""

from typing import Literal
from uuid import UUID

from pydantic import Field

from agents.llm.prompts import ARXIV_REF_PATTERN
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.schemas import PaperRecord
from agents.workers.contracts.base import Report, SkillSpec, Task


class QueueTask(Task):
    """Queue papers for background ingestion, within the daily cap."""

    collection_id: UUID
    papers: list[ArxivPaper]


class QueueReport(Report):
    """The papers that were newly queued."""

    queued: list[ArxivPaper] = []


QUEUE_PAPERS = SkillSpec(
    "ingestion", "queue_papers",
    "Queue arXiv papers for background ingestion, within the daily cap.",
    QueueTask, QueueReport,
)


class IngestPaperTask(Task):
    """Queue one paper, named by arXiv ID, for background ingestion into the collection."""

    collection_id: UUID
    arxiv_id: str = Field(pattern=ARXIV_REF_PATTERN)


class IngestPaperReport(Report):
    """What happened to the request.

    queued: it will be ingested by the next ingest task run. already_held: the registry has the
    paper (ingested, queued, or being ingested). not_found: arXiv has no such paper.
    out_of_scope: its category is not in ARXIV_CATEGORIES. cap_reached: today's limit
    (AGENT_MAX_QUEUED_PER_DAY) is used up. note carries the reason for out_of_scope.
    """

    outcome: Literal["queued", "already_held", "not_found", "out_of_scope", "cap_reached"] = (
        "not_found"
    )
    paper: ArxivPaper | None = None
    note: str = ""


class IngestStatusTask(Task):
    """Ask where a paper stands in this collection (all its versions, or the one named)."""

    collection_id: UUID
    arxiv_id: str = Field(pattern=ARXIV_REF_PATTERN)


class IngestStatusReport(Report):
    """The registry's rows for the paper, newest version first; empty when it was never seen."""

    records: list[PaperRecord] = []


class ReconcileTask(Task):
    """The documents the RAG lists for the collection, to check the registry against."""

    collection_id: UUID
    document_ids: list[UUID]


class ReconcileReport(Report):
    """How many registry rows were marked deleted because their document is gone."""

    deleted: int = 0


RECONCILE_PAPERS = SkillSpec(
    "ingestion", "reconcile_papers",
    "Mark registry papers whose RAG document was deleted, so they are no longer held.",
    ReconcileTask, ReconcileReport,
)

INGEST_PAPER = SkillSpec(
    "ingestion", "ingest_paper",
    "Queue one arXiv paper, by ID, for background ingestion; it is never queued twice.",
    IngestPaperTask, IngestPaperReport,
)
INGEST_STATUS = SkillSpec(
    "ingestion", "ingest_status",
    "Say whether an arXiv paper is queued, being ingested, in the collection, or failed.",
    IngestStatusTask, IngestStatusReport,
)
