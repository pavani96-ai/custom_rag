"""GraphRAG global search (Microsoft's approach) over a document's community summaries.

Map: every community summary is read by the small model in parallel and yields the facts that
help with the question (or NONE). Reduce: one call merges those partial answers into the final
answer. answer_global returns the text; stream_global streams the reduce call.
"""

import contextvars
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from app.config.settings import Settings
from app.guardrails.untrusted import QUESTION_RULE, user_question
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.providers.llm import build_llm
from app.rag.routing.summary import SUMMARY_INSTRUCTIONS, _stream_deltas, _summary_llm

NONE_REPLY = "NONE"
MAP_PROMPT = (
    "Below is one report about part of a document. List, as short bullet points, the facts in "
    "it that help answer the question. Keep names, numbers and events. If it has nothing "
    "relevant, reply exactly NONE. Use only the report. " + QUESTION_RULE +
    "\n\nReport:\n{report}\n\nQuestion: {question}\n\nFacts:"
)
REDUCE_PROMPT = (
    "{instructions}\n\nThe context is a set of fact lists, each from one part of the whole "
    "document, in no particular order. Merge them into one answer; put events in story order "
    "when the facts show it.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def map_reports(settings: Settings, question: str, reports: list[str]) -> list[str]:
    """Run the map call on every report in parallel; keep the non-empty fact lists."""
    llm = build_llm(settings, model=settings.gemini_summary_model, timeout_ms=60_000)
    wrapped = user_question(question)

    def read(report: str) -> str:
        """Return the facts one report gives for the question."""
        return str(llm.complete(MAP_PROMPT.format(report=report, question=wrapped)).text).strip()

    context = contextvars.copy_context()
    with timed_stage("graph_global_map"), llm_stage("graph_global_map"):
        with ThreadPoolExecutor(settings.graph_global_workers) as pool:
            facts = list(pool.map(lambda report: context.copy().run(read, report), reports))
    return [text for text in facts if text and not text.upper().startswith(NONE_REPLY)]


def reduce_prompt(question: str, facts: list[str], profile: str) -> str:
    """Build the merge prompt: the fact lists, then the question with any table facts."""
    context = "\n\n".join(f"Part {number}:\n{text}" for number, text in enumerate(facts, 1))
    asked = f"{question}\n\n{profile}" if profile else question
    return REDUCE_PROMPT.format(
        instructions=SUMMARY_INSTRUCTIONS, context=context, question=user_question(asked)
    )


def answer_global(
    settings: Settings, question: str, reports: list[str], profile: str = ""
) -> str:
    """Answer a whole-document question: map over the reports, then one merging call."""
    facts = map_reports(settings, question, reports)
    llm = _summary_llm(settings)
    with timed_stage("graph_global_reduce"), llm_stage("graph_global_reduce"):
        return str(llm.complete(reduce_prompt(question, facts, profile)).text)


def stream_global(
    settings: Settings, question: str, reports: list[str], profile: str = ""
) -> Iterator[str]:
    """Like answer_global, but stream the merging call."""
    facts = map_reports(settings, question, reports)
    return _stream_deltas(_summary_llm(settings), reduce_prompt(question, facts, profile))
