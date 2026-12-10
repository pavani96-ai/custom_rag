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
