"""Grader skills: grade passages (and ask Discovery for papers), rewrite, classify."""

from typing import Literal
from uuid import UUID

from agents.retrieval.models import Passage
from agents.workers.contracts.base import Report, SkillSpec, Task


class GradeTask(Task):
    """Grade the passages. With can_discover the grader may hand the search for missing papers
    to Discovery itself (peer delegation, no supervisor hop)."""

    collection_id: UUID
    question: str
    passages: list[Passage]
    can_discover: bool = False


class GradeReport(Report):
    """The kept passages (best first), whether they are enough, and what is missing.

    delegated: the grader asked Discovery for papers. pending_papers: titles it queued for
    background ingestion. peer_error: the delegation failed (the grade itself stands).
    """

    relevant: list[Passage] = []
    sufficient: bool = False
    missing: str = ""
    needs_papers: bool = False
    delegated: bool = False
    pending_papers: list[str] = []
    peer_error: str | None = None


class RewriteTask(Task):
    """Write a new search query for what the passages did not cover."""

    question: str
    tried: list[str]
    missing: str = ""


class RewriteReport(Report):
    """The new query."""

    query: str = ""


class ClassifyTask(Task):
    """Decide whether a question is a simple lookup or a research question."""

    question: str


class ClassifyReport(Report):
    """The route."""

    route: Literal["lookup", "research"] = "research"


GRADE = SkillSpec(
    "grader", "grade_passages",
    "Keep the passages that help a question, say whether they are enough and what is missing; "
    "when the missing part is probably in papers the collection lacks, ask Discovery for them.",
    GradeTask, GradeReport,
)

REWRITE = SkillSpec(
    "grader", "rewrite_query",
    "Write a new search query for what the passages tried so far did not cover.",
    RewriteTask, RewriteReport,
)

CLASSIFY = SkillSpec(
    "grader", "classify_question",
    "Say whether a question is a simple lookup or needs the research loop.",
    ClassifyTask, ClassifyReport,
)
