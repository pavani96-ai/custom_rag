"""Discovery skill: find arXiv papers the collection lacks."""

from datetime import datetime
from uuid import UUID

from pydantic import Field

from agents.llm.prompts import ARXIV_REF_PATTERN
from agents.papers.arxiv.models import ArxivPaper
from agents.workers.contracts.base import Report, SkillSpec, Task
from app.config.settings import ArxivCategory


class FindTask(Task):
    """Find papers the collection lacks on arXiv, and have them queued for ingestion."""

    collection_id: UUID
    question: str
    missing: str = ""


class FindReport(Report):
    """How many arXiv hits there were and the papers that were queued (title, ID, link)."""

    found: int = 0
    queued_papers: list[str] = []


FIND_PAPERS = SkillSpec(
    "discovery", "find_papers",
    "Search arXiv for papers the collection does not hold and have them queued for ingestion.",
    FindTask, FindReport,
)


class SearchArxivTask(Task):
    """Search arXiv by keyword, inside the configured categories (no model call, nothing queued).

    category narrows the search to one of ARXIV_CATEGORIES; since keeps papers last updated at or
    after it. Only letters, digits, and hyphens of the query are used.
    """

    query: str = Field(min_length=1, max_length=200)
    category: ArxivCategory | None = None
    since: datetime | None = None
    limit: int = Field(10, ge=1, le=50)


class SearchArxivReport(Report):
    """The matching papers, best match first; note says why nothing was searched, if so."""

    papers: list[ArxivPaper] = []
    note: str = ""


class GetPaperTask(Task):
    """Look one paper up by arXiv ID (its latest version unless the ID names one)."""

    arxiv_id: str = Field(pattern=ARXIV_REF_PATTERN)


class GetPaperReport(Report):
    """The paper's metadata, or None when arXiv has no such paper."""

    paper: ArxivPaper | None = None


SEARCH_ARXIV = SkillSpec(
    "discovery", "search_arxiv",
    "Search arXiv by keyword inside the configured categories; nothing is queued.",
    SearchArxivTask, SearchArxivReport,
)
GET_PAPER = SkillSpec(
    "discovery", "get_paper", "Look up one arXiv paper's metadata by its ID.",
    GetPaperTask, GetPaperReport,
)
