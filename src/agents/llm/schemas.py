"""What the grader, rewriter, and answer writer must reply with (Gemini response schemas).

Each reply is validated with these models before it enters the graph state. The reply text is
data from a model that has read user text and passages: it is never logged.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from agents.supervisor.state import Route

if TYPE_CHECKING:  # client.py imports this module, so a runtime import would be circular
    from agents.llm.client import AgentLlm


class PassageGrade(BaseModel):
    """One passage's verdict, by the 1-based number it had in the grader's prompt."""

    model_config = ConfigDict(frozen=True)

    passage: int = Field(ge=1)
    relevant: bool


class GradeResult(BaseModel):
    """The grader's reply: a verdict per passage and whether the relevant ones are enough."""

    model_config = ConfigDict(frozen=True)

    grades: list[PassageGrade]
    sufficient: bool
    missing: str = Field("", max_length=300)  # what is still needed; empty when sufficient
    # True when what is missing is probably in papers this collection does not hold at all
    new_papers: bool = False


class QueryRewrite(BaseModel):
    """A new search query for a question the first passages did not answer."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)  # the length cap is AGENT_REWRITE_MAX_CHARS, checked in code


class StandaloneQuestion(BaseModel):
    """A follow-up question rewritten so it stands on its own."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)  # the length cap is AGENT_REWRITE_MAX_CHARS, in code


class HistorySummary(BaseModel):
    """The rolling summary of the older turns of a conversation."""

    model_config = ConfigDict(frozen=True)

    summary: str = Field(min_length=1)  # the word cap is AGENT_SUMMARY_MAX_WORDS, in code


class ArxivQuery(BaseModel):
    """Keywords for an arXiv search for the papers the passages did not cover."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)  # the length cap is AGENT_REWRITE_MAX_CHARS, checked in code


class DraftAnswer(BaseModel):
    """The writer's reply: an answer with [n] markers, or answerable false when it cannot."""

    model_config = ConfigDict(frozen=True)

    answerable: bool
    text: str


class RouteChoice(BaseModel):
    """The supervisor's route for a question: one search and the RAG's answer, or the loop."""

    model_config = ConfigDict(frozen=True)

    route: Route


@dataclass(frozen=True)
class ResearchModels:
    """The two models of the graded loop: a small one to grade and rewrite, one to answer."""

    grader: "AgentLlm"
    writer: "AgentLlm"


@dataclass(frozen=True)
class Reply[T: BaseModel]:
    """A validated model reply and the USD the call cost (0 when the model reports no tokens)."""

    value: T
    cost_usd: float
