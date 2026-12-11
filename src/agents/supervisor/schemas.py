"""What a research run reports: a progress step, and the end of the run."""

from dataclasses import dataclass

from agents.llm.prompts import Step
from agents.retrieval.models import Passage
from agents.supervisor.state import CitedAnswer


@dataclass(frozen=True)
class ResearchStatus:
    """A step that just finished, and the step that runs next (what a progress view shows)."""

    step: Step
    text: str  # safe to show: counts only, never question or passage text
    next: Step
    found: int | None = None  # passages found so far (set after a search or a grade)
    kept: int | None = None  # passages the grader kept (set after a grade)


@dataclass(frozen=True)
class ResearchDone:
    """The end of a run: its trace, its answer, the passages the grader kept, and its usage."""

    trace_id: str
    answer: CitedAnswer
    relevant: list[Passage]
    steps: int = 0
    cost_usd: float = 0.0  # the agents' own model calls (grader, rewrite, query, writer)


ResearchEvent = ResearchStatus | ResearchDone
