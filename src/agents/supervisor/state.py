"""The graph state every agent shares (docs/plan.md, "QueryMesh" > "Shared state").

Fields are added on purpose, milestone by milestone, each with a type. No untyped dicts.
"""

from typing import Literal, NotRequired, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from agents.retrieval.models import Passage


class Citation(BaseModel):
    """One source an answer cites, by its marker number in the answer text."""

    model_config = ConfigDict(frozen=True)

    marker: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int


class CitedAnswer(BaseModel):
    """The answer returned to the user. limited_by names the cap that stopped it, if any."""

    model_config = ConfigDict(frozen=True)

    text: str
    citations: list[Citation]
    limited_by: str | None = None
    # Titles of papers a question queued for background ingestion: not in this answer yet.
    pending_papers: list[str] = []


class Turn(BaseModel):
    """One finished question and its answer, kept word for word in a conversation's history."""

    model_config = ConfigDict(frozen=True)

    question: str  # user text: never logged
    answer: str  # model text, cut at AGENT_HISTORY_ANSWER_CHARS: never logged


Decision = Literal["enough", "rewrite"]
# lookup and summary go to the RAG's own routed answer; multihop and research run the loop (a
# multihop question searches by parts); off_topic is refused with no search.
Route = Literal["lookup", "summary", "multihop", "research", "off_topic"]


class MeshState(TypedDict):
    """State of one question as it moves through the graph."""

    question: str  # user text, never logged; the standalone form once history has rewritten it
    collection_id: UUID
    trace_id: str  # also sent to the RAG as X-Request-ID
    passages: NotRequired[list[Passage]]  # every passage retrieved so far, without repeats
    answer: NotRequired[CitedAnswer]
    steps: NotRequired[int]
    tool_calls: NotRequired[int]
    cost_usd: NotRequired[float]
    route: NotRequired[Route]  # the supervisor's classification, when AGENT_LOOKUP_ROUTE is on
    # Graded research loop (milestone 3). Only the research graph sets these.
    queries: NotRequired[list[str]]  # the question, then each rewrite; the last is searched next
    rewrites: NotRequired[int]  # rewrites done so far
    relevant: NotRequired[list[Passage]]  # passages the grader kept, best first
    decision: NotRequired[Decision]  # the grader's verdict on the passages kept so far
    missing: NotRequired[str]  # what the grader says is still needed (model text: never logged)
    # Discovery (milestone 4): the grader's delegations to Discovery so far, and titles of the
    # papers the last one queued for background ingestion (not searchable until the ingest task
    # is done).
    discoveries: NotRequired[int]
    pending_papers: NotRequired[list[str]]
    # Conversation memory (2026-12-11). The thread is the conversation, so these three outlive
    # one question (every other field above is reset when a question starts).
    asked: NotRequired[str]  # the question as the user typed it (user text: never logged)
    history: NotRequired[list[Turn]]  # the last AGENT_HISTORY_TURNS turns, word for word
    summary: NotRequired[str]  # rolling summary of the older turns (model text: never logged)
    # Who owns the conversation (the RAG-verified user ID; "" when no gateway sets one). A
    # conversation ID used by someone else starts a conversation of its own.
    owner: NotRequired[str]
