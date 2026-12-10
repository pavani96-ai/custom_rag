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


Decision = Literal["enough", "rewrite", "discover"]


class MeshState(TypedDict):
    """State of one question as it moves through the graph."""

    question: str  # user text: never logged
    collection_id: UUID
    trace_id: str  # also sent to the RAG as X-Request-ID
    passages: NotRequired[list[Passage]]  # every passage retrieved so far, without repeats
    answer: NotRequired[CitedAnswer]
    steps: NotRequired[int]
    tool_calls: NotRequired[int]
    cost_usd: NotRequired[float]
    # Graded research loop (milestone 3). Only the research graph sets these.
    queries: NotRequired[list[str]]  # the question, then each rewrite; the last is searched next
    rewrites: NotRequired[int]  # rewrites done so far
    relevant: NotRequired[list[Passage]]  # passages the grader kept, best first
    decision: NotRequired[Decision]  # the grader's verdict on the passages kept so far
    missing: NotRequired[str]  # what the grader says is still needed (model text: never logged)
    # Discovery (milestone 4): arXiv searches done so far, and papers the last one added.
    discoveries: NotRequired[int]
    new_papers: NotRequired[int]
