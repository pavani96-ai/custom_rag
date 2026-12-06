"""The summary route: answer a whole-document question in one call over the document's parts.

Summary questions need the whole document, not the top few passages. The parts are the nodes of
the document's stored summary tree (built once after indexing, rag/summary_tree/), from the most
detailed level that fits SUMMARY_CONTEXT_NODES, or the chunks themselves when the document is
short enough to have no tree. answer_from_tree and stream_from_tree make the one call.
"""

from collections.abc import Iterator
from contextlib import closing

from llama_index.core.llms import LLM
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.guardrails.untrusted import QUESTION_RULE, user_question
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.providers.llm import build_llm
from app.rag.storage.vectorstore import load_chunk_texts

SUMMARY_INSTRUCTIONS = (
    "Summarize the document in the context. Cover every section and category it names. "
    "Keep the qualifier on every figure (for example 'completed only'). State the count for each "
    "status, type, or class when the context gives one. List every named item separately; do not "
    "merge two items into one. Note repeated names and other data oddities. Do not add facts "
    "that are not in the context. Figures under 'Table facts' are exact: use them for counts "
    "and do not recount them from the text. If the context does not cover part of the document "
    "(such as its end), say so; never guess what happens there. " + QUESTION_RULE
)
# The document parts come before the question, so two questions about the same document share a
# long prefix that Gemini's prompt cache can reuse.
TREE_PROMPT = (
    "{instructions}\n\nThe context is a summary of the whole document, in order, part by "
    "part.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def fetch_summary_texts(settings: Settings, document_ids: list[str]) -> tuple[list[str], int]:
    """Load the chunk texts of the given ready documents and the total chunk count."""
    if not document_ids:
        return [], 0
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=30)) as client:
        return load_chunk_texts(client, document_ids, settings)


def answer_from_tree(
    settings: Settings, question: str, nodes: list[str], profile: str = ""
) -> str:
    """Answer a summary question in one call over the stored summary tree's nodes."""
    llm = _summary_llm(settings)
    with timed_stage("summary_tree_answer"), llm_stage("summary"):
        return str(llm.complete(_tree_prompt(question, nodes, profile)).text)


def stream_from_tree(
    settings: Settings, question: str, nodes: list[str], profile: str = ""
) -> Iterator[str]:
    """Like answer_from_tree, but stream the answer call."""
    llm = _summary_llm(settings)
    return _stream_deltas(llm, _tree_prompt(question, nodes, profile))


def _summary_llm(settings: Settings) -> LLM:
    """Return the summary model with its own, longer timeout."""
    return build_llm(
        settings,
        thinking_level=settings.summary_thinking_level,
        timeout_ms=settings.summary_answer_timeout_ms,
    )


def _stream_deltas(llm: LLM, prompt: str) -> Iterator[str]:
    """Yield the answer's text pieces as the model streams them.

    The stage is set only while the stream is created: a generator resumed across yields can
    run in another context, where resetting the context variable raises ValueError.
    """
    with llm_stage("summary"):
        stream = llm.stream_complete(prompt)
    for response in stream:
        if response.delta:
            yield response.delta


def _tree_prompt(question: str, nodes: list[str], profile: str) -> str:
    """Build the single-call prompt: instructions, question (with table facts), and the parts."""
    context = "\n\n".join(f"Part {number}:\n{text}" for number, text in enumerate(nodes, 1))
    wrapped = user_question(_with_profile(question, profile))
    return TREE_PROMPT.format(instructions=SUMMARY_INSTRUCTIONS, question=wrapped, context=context)


def _with_profile(question: str, profile: str) -> str:
    """Return the question followed by the exact table facts, when there are any."""
    return f"{question}\n\n{profile}" if profile else question
