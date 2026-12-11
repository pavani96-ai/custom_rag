"""Conversation memory calls (owner, 2026-12-11): make a follow-up stand alone, and fold older
turns into a rolling summary. Both are small-model calls and cost nothing when there is no history.
"""

from agents.exceptions import ModelOutputError
from agents.llm import prompts
from agents.llm.client import AgentLlm
from agents.llm.schemas import HistorySummary, StandaloneQuestion
from agents.supervisor.state import Turn
from app.config.settings import Settings

CONDENSE_STAGE = "agent_condense"
SUMMARIZE_STAGE = "agent_summarize"


def turns_text(turns: list[Turn]) -> str:
    """Write the turns as question and answer blocks (data for the model, never instructions)."""
    return "\n\n".join(f"Q: {t.question}\nA: {t.answer}" for t in turns) or "(none)"


async def condense_question(
    llm: AgentLlm, question: str, summary: str, turns: list[Turn], settings: Settings
) -> tuple[str, float]:
    """Rewrite a follow-up as a standalone question; return it and the call's cost.

    With no summary and no turns the question is returned as it is, with no model call. A reply
    over AGENT_REWRITE_MAX_CHARS is refused rather than cut, because a cut question can change.
    """
    if not summary and not turns:
        return question, 0.0
    prompt = prompts.CONDENSE_PROMPT.format(
        data_note=prompts.DATA_NOTE, summary=summary or "(none)", turns=turns_text(turns),
        question=question, max_chars=settings.agent_rewrite_max_chars,
    )
    reply = await llm.reply(prompt, StandaloneQuestion, CONDENSE_STAGE)
    standalone = " ".join(reply.value.question.split())
    if not standalone or len(standalone) > settings.agent_rewrite_max_chars:
        raise ModelOutputError(CONDENSE_STAGE)
    return standalone, reply.cost_usd


async def summarize_turns(
    llm: AgentLlm, summary: str, turns: list[Turn], settings: Settings
) -> tuple[str, float]:
    """Fold the turns into the rolling summary; return the new summary and the call's cost.

    A reply over AGENT_SUMMARY_MAX_WORDS is refused, so the summary cannot grow without bound.
    """
    prompt = prompts.SUMMARIZE_PROMPT.format(
        data_note=prompts.DATA_NOTE, summary=summary or "(none)", turns=turns_text(turns),
        max_words=settings.agent_summary_max_words,
    )
    reply = await llm.reply(prompt, HistorySummary, SUMMARIZE_STAGE)
    folded = " ".join(reply.value.summary.split())
    if not folded or len(folded.split()) > settings.agent_summary_max_words:
        raise ModelOutputError(SUMMARIZE_STAGE)
    return folded, reply.cost_usd
