"""The answer writer and the citation check: the answer cites only passages the grader kept."""


from agents.exceptions import CitationError
from agents.llm import prompts
from agents.llm.client import AgentLlm
from agents.llm.grading import numbered_passages
from agents.llm.schemas import DraftAnswer
from agents.retrieval.models import Passage
from agents.supervisor.graph import citation
from agents.supervisor.state import CitedAnswer
from app.config.settings import Settings

ANSWER_STAGE = "agent_answer"


async def write_answer(
    llm: AgentLlm, question: str, passages: list[Passage], missing: str, settings: Settings
) -> tuple[CitedAnswer, float]:
    """Write the answer from the kept passages and check its citations; return it and the cost.

    `missing` is what the grader said was still needed; it is appended when not empty, so a
    partial answer says what it lacks. Raises CitationError for a bad citation.
    """
    prompt = prompts.ANSWER_PROMPT.format(
        data_note=prompts.DATA_NOTE, question=question,
        passages=numbered_passages(passages, settings.agent_grade_passage_chars),
    )
    reply = await llm.reply(prompt, DraftAnswer, ANSWER_STAGE)
    if not reply.value.answerable:
        refusal = with_missing(prompts.NOT_ANSWERABLE, missing)
        return CitedAnswer(text=refusal, citations=[]), reply.cost_usd
    return checked_answer(reply.value.text, passages, missing), reply.cost_usd


def checked_answer(text: str, passages: list[Passage], missing: str) -> CitedAnswer:
    """Number the cited passages 1, 2, ... in order of first use and build the answer.

    Raises CitationError when a marker is not a passage number or the text cites nothing.
    """
    text = split_grouped_markers(text.strip())
    used = _markers_in_order(text, len(passages))
    renumber = {old: new for new, old in enumerate(used, start=1)}
    body = prompts.MARKER.sub(lambda m: f"[{renumber[int(m.group(1))]}]", text)
    body = with_missing(body, missing)
    citations = [citation(renumber[n], passages[n - 1]) for n in used]
    return CitedAnswer(text=body, citations=citations)


def with_missing(text: str, missing: str) -> str:
    """Append what the grader says is still missing, so a refusal or partial answer says why."""
    return f"{text}\n\n{prompts.STILL_MISSING.format(missing=missing)}" if missing else text


def split_grouped_markers(text: str) -> str:
    """Write a grouped citation like [3, 4] as [3][4], so each number is checked and renumbered."""
    return prompts.GROUPED_MARKER.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text
    )


def _markers_in_order(text: str, count: int) -> list[int]:
    """Return the distinct [n] numbers in the text, first use first; reject unknown numbers."""
    used: list[int] = []
    for found in prompts.MARKER.findall(text):
        number = int(found)
        if not 1 <= number <= count:
            raise CitationError(f"marker {number} is not one of the {count} passages")
        if number not in used:
            used.append(number)
    if not used:
        raise CitationError("the answer cites no passage")
    return used



def citation_problems(answer: CitedAnswer, passages: list[Passage]) -> list[str]:
    """List what is wrong with the answer's citations against the passages it was written from.

    Every [n] in the text needs a citation entry with that marker, and every entry must name one
    of the given passages (same chunk, document, file, and page). Empty means all hold. The
    problems are fixed texts with a marker number only, never answer or passage text.
    """
    text = split_grouped_markers(answer.text)
    markers = list(dict.fromkeys(int(n) for n in prompts.MARKER.findall(text)))
    if not markers:
        return [prompts.CITES_NOTHING]
    entries = {c.marker: c for c in answer.citations}
    by_chunk = {p.chunk_id: p for p in passages}
    problems = [
        prompts.MARKER_WITHOUT_CITATION.format(marker=m) for m in markers if m not in entries
    ]
    for marker, entry in sorted(entries.items()):
        passage = by_chunk.get(entry.chunk_id)
        if passage is None:
            problems.append(prompts.CITATION_NOT_GIVEN.format(marker=marker))
        elif (entry.document_id, entry.filename, entry.page) != (
            passage.document_id, passage.filename, passage.page
        ):
            problems.append(prompts.CITATION_MISMATCH.format(marker=marker))
    return problems
