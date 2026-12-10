"""The answer writer and the citation check: the answer cites only passages the grader kept."""

import re

from agents.llm.client import AgentLlm
from agents.llm.grading import numbered_passages
from agents.llm.prompts import ANSWER_PROMPT, DATA_NOTE, NOT_ANSWERABLE, STILL_MISSING
from agents.llm.schemas import DraftAnswer
from agents.retrieval.models import Passage
from agents.supervisor.graph import citation
from agents.supervisor.state import CitedAnswer
from app.config.settings import Settings

ANSWER_STAGE = "agent_answer"
MARKER = re.compile(r"\[(\d+)\]")
GROUPED_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")  # a model may write [3, 4]


class CitationError(Exception):
    """The drafted answer cites a number that is not a passage it was given, or cites nothing."""


async def write_answer(
    llm: AgentLlm, question: str, passages: list[Passage], missing: str, settings: Settings
) -> tuple[CitedAnswer, float]:
    """Write the answer from the kept passages and check its citations; return it and the cost.

    `missing` is what the grader said was still needed; it is appended when not empty, so a
    partial answer says what it lacks. Raises CitationError for a bad citation.
    """
    prompt = ANSWER_PROMPT.format(
        data_note=DATA_NOTE, question=question,
        passages=numbered_passages(passages, settings.agent_grade_passage_chars),
    )
    reply = await llm.reply(prompt, DraftAnswer, ANSWER_STAGE)
    if not reply.value.answerable:
        return CitedAnswer(text=NOT_ANSWERABLE, citations=[]), reply.cost_usd
    return checked_answer(reply.value.text, passages, missing), reply.cost_usd


def checked_answer(text: str, passages: list[Passage], missing: str) -> CitedAnswer:
    """Number the cited passages 1, 2, ... in order of first use and build the answer.

    Raises CitationError when a marker is not a passage number or the text cites nothing.
    """
    text = split_grouped_markers(text.strip())
    used = _markers_in_order(text, len(passages))
    renumber = {old: new for new, old in enumerate(used, start=1)}
    body = MARKER.sub(lambda m: f"[{renumber[int(m.group(1))]}]", text)
    if missing:
        body = f"{body}\n\n{STILL_MISSING.format(missing=missing)}"
    citations = [citation(renumber[n], passages[n - 1]) for n in used]
    return CitedAnswer(text=body, citations=citations)


def split_grouped_markers(text: str) -> str:
    """Write a grouped citation like [3, 4] as [3][4], so each number is checked and renumbered."""
    return GROUPED_MARKER.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text
    )


def _markers_in_order(text: str, count: int) -> list[int]:
    """Return the distinct [n] numbers in the text, first use first; reject unknown numbers."""
    used: list[int] = []
    for found in MARKER.findall(text):
        number = int(found)
        if not 1 <= number <= count:
            raise CitationError(f"marker {number} is not one of the {count} passages")
        if number not in used:
            used.append(number)
    if not used:
        raise CitationError("the answer cites no passage")
    return used

