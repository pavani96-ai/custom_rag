"""Cached generic summaries: a plain "summarize X" question costs no summary model call.

Owner's decision (2026-12-07, generic + focus): one generic summary per document is stored the
first time someone asks for it, under an identity made of the chunk texts in order, the summary
model, and SUMMARY_VERSION. A small model call decides whether a question is about the document
at all (an off-topic one gets the fixed off-topic reply with no summary call) and whether it asks
only for a general summary; a question that asks for a specific part runs tree_summarize as
before and is not stored. A failed decision counts as focused, which is always correct (the
summary prompt also refuses off-topic questions) and only costs more.
"""

import hashlib
from collections.abc import Callable
from typing import Literal

import psycopg

from app.config.settings import Settings
from app.db.document_summaries import cached_summary, store_summary
from app.guardrails.untrusted import user_question
from app.observability import get_logger
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import GENERIC_SUMMARY_QUESTION, SUMMARY_FOCUS_PROMPT
from app.rag.providers.llm import build_llm, json_chat
from app.schema.models import SummaryFocus

logger = get_logger(__name__)

# Bump when SUMMARY_INSTRUCTIONS or the summary pipeline changes, so stored summaries are rebuilt.
SUMMARY_VERSION = "2026-12-07.1"

Focus = Literal["off_topic", "generic", "focused"]


def summary_identity(texts: list[str], model: str) -> str:
    """Hash the chunk texts in order, the summary model, and the summary version."""
    digest = hashlib.sha256()
    for part in (SUMMARY_VERSION, model, *texts):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def summary_focus(settings: Settings, question: str, filename: str) -> Focus:
    """Return off_topic, generic, or focused for a summary question ("focused" on failure)."""
    prompt = SUMMARY_FOCUS_PROMPT.format(filename=filename, question=user_question(question))
    try:
        with timed_stage("summary_focus"), llm_stage("summary_focus"):
            llm = build_llm(settings, model=settings.gemini_summary_model)
            reply = json_chat(llm, prompt, SummaryFocus)
        focus = SummaryFocus.model_validate_json(reply)
    except Exception:
        logger.exception("summary_focus_failed")
        return "focused"
    if not focus.about_document:
        return "off_topic"
    return "generic" if focus.generic else "focused"


def generic_summary(
    conn: psycopg.Connection, document_id: str, texts: list[str], model: str,
    summarize: Callable[[str], str],
) -> str:
    """Return the document's stored generic summary, writing and storing it on a miss.

    summarize answers one question over the texts (tree_summarize). A failed store is logged
    and the summary is still returned.
    """
    identity = summary_identity(texts, model)
    cached = cached_summary(conn, document_id, identity)
    if cached is not None:
        logger.info("summary_cache_hit", document_id=document_id)
        return cached
    text = summarize(GENERIC_SUMMARY_QUESTION)
    try:
        store_summary(conn, document_id, identity, model, text)
    except Exception:
        logger.exception("summary_store_failed", document_id=document_id)
    return text
