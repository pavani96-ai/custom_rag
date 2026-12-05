"""The summary pipeline: map each chunk batch to notes, then a LlamaIndex tree_summarize.

Summary questions need the whole document, not the top few passages. The ready chunks of one
document are loaded in document order (up to SUMMARY_MAX_CHUNKS). When the document is larger
than one batch, each batch of SUMMARY_MAP_BATCH chunks is turned into a list of named items,
figures and counts (the map step). The notes keep their order and go to a SummaryIndex with
tree_summarize, which writes the answer from the notes. Nothing is cached, so each summary
question makes its LLM calls again.
"""

import contextvars
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from llama_index.core import PromptTemplate, SummaryIndex
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.base.response.schema import StreamingResponse
from llama_index.core.llms import LLM
from llama_index.core.schema import TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings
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
    "and do not recount them from the text."
)
EXTRACT_INSTRUCTIONS = (
    "List every named item, number, count, status, and qualifier in the text below, one per "
    "line. Use short phrases, not prose. Do not drop or merge items."
)


def fetch_summary_texts(settings: Settings, document_ids: list[str]) -> tuple[list[str], int]:
    """Load the chunk texts of the given ready documents and the total chunk count."""
    if not document_ids:
        return [], 0
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=30)) as client:
        return load_chunk_texts(client, document_ids, settings)


def answer_summary(settings: Settings, question: str, texts: list[str], profile: str = "") -> str:
    """Answer a summary question from the chunk texts of one document.

    The profile (exact table facts) is appended to the query, so every tree level sees it.
    """
    with timed_stage("summary_map"):
        notes = notes_for(settings, texts)
    engine = build_summary_engine(settings, notes)
    with timed_stage("summary_reduce"), llm_stage("summary"):
        return str(engine.query(_with_profile(question, profile)))


def stream_summary(
    settings: Settings, question: str, texts: list[str], profile: str = ""
) -> Iterator[str]:
    """Like answer_summary, but stream the last tree_summarize call.

    The map step and every tree level but the last run now; the returned iterator streams the
    final call, which touches no database, so it can be read after the request's connection
    closes.
    """
    with timed_stage("summary_map"):
        notes = notes_for(settings, texts)
    engine = build_summary_engine(settings, notes, streaming=True)
    with timed_stage("summary_reduce"), llm_stage("summary"):
        response = engine.query(_with_profile(question, profile))
    if isinstance(response, StreamingResponse) and response.response_gen is not None:
        return response.response_gen
    return iter([str(response)])


def _with_profile(question: str, profile: str) -> str:
    """Return the question followed by the exact table facts, when there are any."""
    return f"{question}\n\n{profile}" if profile else question


def notes_for(settings: Settings, texts: list[str]) -> list[str]:
    """Return the texts to summarize: the chunks themselves when they fit one batch, else notes."""
    if len(texts) <= settings.summary_map_batch:
        return texts
    return extract_notes(settings, texts)


def extract_notes(settings: Settings, texts: list[str]) -> list[str]:
    """Run the map step: one extraction call per batch, returned in document order."""
    batches = _batches(texts, settings.summary_map_batch)
    llm = build_llm(settings, thinking_level=settings.summary_thinking_level)
    with ThreadPoolExecutor(max_workers=max(1, settings.summary_map_workers)) as pool:
        # Each call runs in a copy of the caller's context, so its trace span nests correctly.
        futures = [
            pool.submit(contextvars.copy_context().run, _extract_batch, llm, batch)
            for batch in batches
        ]
        return [future.result() for future in futures]


def build_summary_engine(
    settings: Settings, texts: list[str], streaming: bool = False
) -> BaseQueryEngine:
    """Return a tree_summarize query engine over one text node per text.

    The Gemini answer model is passed in directly, so no LlamaIndex global default is used.
    SummaryIndex does not embed its nodes, so no embedding provider is called. use_async runs
    the calls of each tree level at the same time. streaming streams the final call only.
    """
    nodes = [TextNode(text=text) for text in texts]
    index = SummaryIndex(nodes, show_progress=False)
    return index.as_query_engine(
        response_mode="tree_summarize",
        llm=build_llm(settings, thinking_level=settings.summary_thinking_level),
        summary_template=_summary_template(),
        use_async=True,
        streaming=streaming,
    )


def _summary_template() -> PromptTemplate:
    """Return the tree_summarize prompt with the summary instructions in front of the context."""
    template = (
        f"{SUMMARY_INSTRUCTIONS}\n\nQuestion: {{query_str}}\n\nContext:\n{{context_str}}\n\nAnswer:"
    )
    return PromptTemplate(template)


def _batches(texts: list[str], size: int) -> list[list[str]]:
    """Split the texts into consecutive batches of at most `size` items."""
    step = max(1, size)
    return [texts[start : start + step] for start in range(0, len(texts), step)]


def _extract_batch(llm: LLM, batch: list[str]) -> str:
    """Ask the model for the items in one batch of chunk texts."""
    prompt = f"{EXTRACT_INSTRUCTIONS}\n\n" + "\n\n".join(batch)
    with llm_stage("summary_map"):
        return str(llm.complete(prompt).text)
