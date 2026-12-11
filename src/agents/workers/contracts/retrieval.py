"""Retrieval skills: search, ask, list the collection's documents, and say who the caller is."""

from uuid import UUID

from pydantic import Field

from agents.retrieval.models import Answer, DocumentOut, Passage
from agents.workers.contracts.base import Report, SkillSpec, Task


class SearchTask(Task):
    """Search the collection for passages."""

    collection_id: UUID
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(ge=1, le=40)
    multihop: bool = False  # the question links several facts: the RAG searches its parts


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


class WhoTask(Task):
    """Ask the RAG who the signed-in caller is (the token travels in the request, not here)."""


class WhoReport(Report):
    """The caller's user ID, as the RAG verified it."""

    user_id: UUID | None = None


class CollectionTask(Task):
    """Ask whether a collection is a research collection."""

    collection_id: UUID


class CollectionReport(Report):
    """Whether QueryMesh may answer over the collection and add arXiv papers to it."""

    research: bool = False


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

WHO_AM_I = SkillSpec(
    "retrieval", "who_am_i", "Return the user ID the RAG verified for the signed-in caller.",
    WhoTask, WhoReport,
)

GET_COLLECTION = SkillSpec(
    "retrieval", "get_collection",
    "Return whether the collection is a research collection (QueryMesh may use it).",
    CollectionTask, CollectionReport,
)
