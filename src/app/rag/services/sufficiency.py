"""Corrective check for a multihop question (owner, 2026-12-11; replaces the question split).

After the first search, a small model says whether the reranked passages show every fact the
question needs. If not, it names what is missing as short search questions, and the caller
searches those. The check fails open: any provider error or unusable reply means "enough", so
the answer comes from the first search like any other question's.
"""

import json

from pydantic import ValidationError

from app.config.settings import Settings
from app.guardrails.untrusted import model_text
from app.observability.logs import get_logger
from app.observability.metrics import llm_stage, record_sufficiency
from app.observability.tracing import timed_stage
from app.rag.prompts import prompts
from app.rag.providers.llm import ajson_chat, build_llm
from app.schema import models

logger = get_logger(__name__)


async def missing_questions(
    settings: Settings, question: str, sources: list[models.CitedPassage]
) -> list[str]:
    """Return short search questions for the facts the passages lack; empty when they suffice.

    Empty also when the check is off, has no passages to judge, or fails.
    """
    if not settings.sufficiency_check or not sources:
        return []
    try:
        with timed_stage("sufficiency"):
            reply = await _ask_model(settings, question, sources)
    except Exception as caught:  # any provider error: answer from the first search
        logger.warning("sufficiency_failed", error_type=type(caught).__name__)
        record_sufficiency("failed")
        return []
    missing = clean_missing(reply, question, settings.sufficiency_max_missing)
    logger.info("sufficiency_checked", missing=len(missing))
    record_sufficiency("retried" if missing else "enough")
    return missing


def clean_missing(reply: str, question: str, limit: int) -> list[str]:
    """Return the reply's distinct non-empty questions unlike the question, up to limit.

    A reply that says "sufficient" gives none, whatever its list holds.
    """
    try:
        parsed = models.Sufficiency.model_validate_json(reply)
    except ValidationError:
        logger.warning("sufficiency_unusable")
        return []
    if parsed.sufficient:
        return []
    found: list[str] = []
    for item in parsed.missing:
        text = " ".join(item.split())
        if text and text.casefold() != question.casefold() and text not in found:
            found.append(text)
    return found[:limit]


async def _ask_model(
    settings: Settings, question: str, sources: list[models.CitedPassage]
) -> str:
    """Send the check prompt to the small model and return its JSON reply."""
    model = settings.sufficiency_model or settings.gemini_summary_model
    llm = build_llm(settings, model, settings.rewrite_thinking_level)
    passages = [
        {"n": n, "text": model_text(source.passage)[: settings.sufficiency_passage_chars]}
        for n, source in enumerate(sources, start=1)
    ]
    prompt = prompts.SUFFICIENCY_PROMPT.format(
        max_missing=settings.sufficiency_max_missing,
        data=json.dumps({"question": question, "passages": passages}),
    )
    with llm_stage("sufficiency"):
        return await ajson_chat(llm, prompt, models.Sufficiency)
