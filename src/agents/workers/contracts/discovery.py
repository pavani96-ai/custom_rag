"""Discovery skill: find arXiv papers the collection lacks."""

from uuid import UUID

from agents.workers.contracts.base import Report, SkillSpec, Task


class FindTask(Task):
    """Find papers the collection lacks on arXiv, and have them queued for ingestion."""

    collection_id: UUID
    question: str
    missing: str = ""


class FindReport(Report):
    """How many arXiv hits there were and the titles that were queued."""

    found: int = 0
    queued_titles: list[str] = []


FIND_PAPERS = SkillSpec(
    "discovery", "find_papers",
    "Search arXiv for papers the collection does not hold and have them queued for ingestion.",
    FindTask, FindReport,
)
