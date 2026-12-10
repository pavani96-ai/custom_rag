"""Retrieval skills: search, ask, and list the collection's documents."""

from uuid import UUID

from pydantic import Field

from agents.retrieval.models import Answer, DocumentOut, Passage
from agents.workers.contracts.base import Report, SkillSpec, Task


class SearchTask(Task):
    """Search the collection for passages."""

    collection_id: UUID
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(ge=1, le=40)


class SearchReport(Report):
    """The ranked passages."""

    passages: list[Passage] = []


class AskTask(Task):
    """Ask the RAG for its routed, cited answer."""

    collection_id: UUID
    question: str = Field(min_length=1, max_length=2000)


class AskReport(Report):
    """The RAG's answer."""

    answer: Answer | None = None


class ListTask(Task):
    """List the collection's documents."""

    collection_id: UUID


class ListReport(Report):
    """The collection's documents."""

    documents: list[DocumentOut] = []


SEARCH = SkillSpec(
    "retrieval", "search",
    "Return the top reranked passages (filename, page, text) from the collection for a query.",
    SearchTask, SearchReport,
)

ASK = SkillSpec(
    "retrieval", "ask",
    "Return the RAG's own routed, cited answer to a simple question about the collection.",
    AskTask, AskReport,
)

LIST_PAPERS = SkillSpec(
    "retrieval", "list_papers", "List the collection's documents and their indexing status.",
    ListTask, ListReport,
)
