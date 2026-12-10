"""The grader and the query rewriter: small-model calls that decide what the loop does next."""

from dataclasses import dataclass
from typing import Literal

from agents.llm.client import AgentLlm, ModelOutputError
from agents.llm.prompts import (
    ARXIV_QUERY_PROMPT,
    CLASSIFY_PROMPT,
    DATA_NOTE,
    GRADE_PROMPT,
    REWRITE_PROMPT,
)
from agents.llm.schemas import ArxivQuery, GradeResult, QueryRewrite, RouteChoice
from agents.retrieval.models import Passage
from app.config.settings import Settings

GRADE_STAGE = "agent_grade"
REWRITE_STAGE = "agent_rewrite"
DISCOVER_STAGE = "agent_discover"
CLASSIFY_STAGE = "agent_classify"


@dataclass(frozen=True)
class Grading:
    """The kept passages (best first), whether they are enough, and what is still missing.

    needs_papers: what is missing is probably in papers the collection does not hold.
    """

    relevant: list[Passage]
    sufficient: bool
    missing: str
    cost_usd: float
    needs_papers: bool = False


def numbered_passages(passages: list[Passage], max_chars: int) -> str:
    """Return the passages as numbered <passage> blocks, each cut at max_chars."""
    blocks = [
        f'<passage n="{n}" source="{p.filename}, page {p.page}">\n{p.text[:max_chars]}\n</passage>'
        for n, p in enumerate(passages, start=1)
    ]
    return "\n\n".join(blocks)


async def grade_passages(
    llm: AgentLlm, question: str, passages: list[Passage], settings: Settings
) -> Grading:
    """Ask the small model which passages help and whether they are enough.

    With no passages there is nothing to grade and no model call. A verdict for a number that
    was not shown is ignored, and a passage with no verdict is not kept.
    """
    if not passages:
        return Grading([], False, "", 0.0)
    prompt = GRADE_PROMPT.format(
        data_note=DATA_NOTE, question=question,
        passages=numbered_passages(passages, settings.agent_grade_passage_chars),
    )
    reply = await llm.reply(prompt, GradeResult, GRADE_STAGE)
    kept = _kept_numbers(reply.value, len(passages))
    relevant = [p for n, p in enumerate(passages, start=1) if n in kept]
    sufficient = reply.value.sufficient and bool(relevant)
    missing = "" if sufficient else reply.value.missing.strip()
    needs_papers = reply.value.new_papers and not sufficient
    return Grading(relevant, sufficient, missing, reply.cost_usd, needs_papers)


def _kept_numbers(result: GradeResult, count: int) -> set[int]:
    """Return the shown passage numbers the grader marked relevant."""
    return {g.passage for g in result.grades if g.relevant and 1 <= g.passage <= count}


async def rewrite_query(
    llm: AgentLlm, question: str, tried: list[str], missing: str, settings: Settings
) -> tuple[str, float]:
    """Ask the small model for a new search query; return it and the call's cost.

    A reply over AGENT_REWRITE_MAX_CHARS is refused rather than cut, because a cut query can
    change its meaning.
    """
    prompt = REWRITE_PROMPT.format(
        data_note=DATA_NOTE, question=question, tried="\n".join(f"- {q}" for q in tried),
        missing=missing or "(not stated)", max_chars=settings.agent_rewrite_max_chars,
    )
    reply = await llm.reply(prompt, QueryRewrite, REWRITE_STAGE)
    query = " ".join(reply.value.query.split())
    if not query or len(query) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(REWRITE_STAGE)
    return query, reply.cost_usd


async def write_arxiv_query(
    llm: AgentLlm, question: str, missing: str, settings: Settings
) -> tuple[str, float]:
    """Ask the small model for arXiv search keywords; return them and the call's cost.

    A reply over AGENT_REWRITE_MAX_CHARS is refused rather than cut, as for a rewrite.
    """
    prompt = ARXIV_QUERY_PROMPT.format(
        data_note=DATA_NOTE, question=question, missing=missing or "(not stated)",
        max_chars=settings.agent_rewrite_max_chars,
    )
    reply = await llm.reply(prompt, ArxivQuery, DISCOVER_STAGE)
    keywords = " ".join(reply.value.query.split())
    if not keywords or len(keywords) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(DISCOVER_STAGE)
    return keywords, reply.cost_usd


async def classify_question(
    llm: AgentLlm, question: str
) -> tuple[Literal["lookup", "research"], float]:
    """Ask the small model whether the question is a simple lookup or needs the research loop."""
    prompt = CLASSIFY_PROMPT.format(data_note=DATA_NOTE, question=question)
    reply = await llm.reply(prompt, RouteChoice, CLASSIFY_STAGE)
    return reply.value.route, reply.cost_usd
