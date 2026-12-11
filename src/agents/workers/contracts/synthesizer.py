"""Synthesizer skill: write the cited answer."""

from typing import Literal

from agents.retrieval.models import Passage
from agents.supervisor.state import CitedAnswer
from agents.workers.contracts.base import Report, SkillSpec, Task


class WriteTask(Task):
    """Write the cited answer from the kept passages."""

    question: str
    passages: list[Passage]
    missing: str = ""


class WriteReport(Report):
    """The outcome of the writer: an answer, or why there is none to quote.

    citation_rejected: the draft cited a passage it was not given. unusable: the model's reply
    did not fit its schema.
    """

    outcome: Literal["answered", "citation_rejected", "unusable"] = "unusable"
    answer: CitedAnswer | None = None


WRITE = SkillSpec(
    "synthesizer", "write_answer",
    "Write an answer that cites only the given passages by number; reject a bad citation.",
    WriteTask, WriteReport,
)


class CheckTask(Task):
    """Check an answer's citations against the passages it was written from."""

    answer: CitedAnswer
    passages: list[Passage]


class CheckReport(Report):
    """valid is true when every marker has a citation naming one of the given passages."""

    valid: bool = False
    problems: list[str] = []


CHECK_CITATIONS = SkillSpec(
    "synthesizer", "check_citations",
    "Check that every [n] in an answer has a citation that names one of the given passages.",
    CheckTask, CheckReport,
)
