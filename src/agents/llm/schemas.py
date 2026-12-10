"""What the grader, rewriter, and answer writer must reply with (Gemini response schemas).

Each reply is validated with these models before it enters the graph state. The reply text is
data from a model that has read user text and passages: it is never logged.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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

    route: Literal["lookup", "research"]
