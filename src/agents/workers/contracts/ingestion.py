"""Ingestion skill: queue papers for background ingestion."""

from uuid import UUID

from agents.papers.arxiv.models import ArxivPaper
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
