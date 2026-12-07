"""The summary route: answer a whole-document question over every chunk of the document.

Summary questions need the whole document, not the top few passages. Every chunk of the named
document is loaded in document order (no cap) and LlamaIndex's SummaryIndex answers with
tree_summarize: the chunks are packed into as few prompts as the model's context window allows,
each prompt carries the question, and the partial answers are merged until one is left. When the
whole document fits in one prompt (usual with Gemini), that is a single model call. A plain
"summarize X" question is served from a stored generic summary (summary_cache.py). answer_summary
returns the text; stream_summary streams the last call.
"""

from collections.abc import Iterator
from contextlib import closing

from llama_index.core import PromptTemplate, SummaryIndex
from llama_index.core.base.response.schema import StreamingResponse
from llama_index.core.llms import LLM
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings
from app.guardrails.untrusted import user_question
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import SUMMARY_INSTRUCTIONS
from app.rag.providers.llm import build_llm
from app.rag.storage.vectorstore import load_all_chunks

# Owner (2026-12-07): a summary is a short overview of the whole document, not a section-by-section
# dump; the old "cover every section" wording produced 17-22k character answers. No quoted
# example phrases: the model copied the old example 'completed only' into a novel summary.
# 2026-12-07 eval: summaries dropped headline results (a paper's main number, a tax rate) and
# grouped a quarterly form under "annual forms", hence the main-figures and labels rules.
# tree_summarize fills {context_str} with document text, or with earlier partial answers when the
# document needed several prompts; {query_str} is the wrapped question.
SUMMARY_TEMPLATE = PromptTemplate(
    SUMMARY_INSTRUCTIONS
    + "\n\nThe context is the document's text in order, or answers that each cover one "
    "part of it, in order.\n\nContext:\n{context_str}\n\nQuestion: {query_str}\n\nAnswer:"
)


def load_document_texts(settings: Settings, document_id: str) -> list[str]:
    """Return the text of every chunk of one document, in document order (no cap)."""
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=30)) as client:
        chunks = load_all_chunks(client, document_id, settings)
    return [text for _, text in chunks if text.strip()]


def summary_engine(llm: LLM, texts: list[str], streaming: bool) -> BaseQueryEngine:
    """Return a SummaryIndex query engine over the texts that answers with tree_summarize."""
    index = SummaryIndex([TextNode(text=text) for text in texts])
    return index.as_query_engine(
        llm=llm, response_mode=ResponseMode.TREE_SUMMARIZE, summary_template=SUMMARY_TEMPLATE,
        use_async=True, streaming=streaming,
    )


def answer_summary(settings: Settings, question: str, texts: list[str]) -> str:
    """Answer a summary question over all of the document's chunk texts."""
    engine = summary_engine(_summary_llm(settings), texts, streaming=False)
    with timed_stage("summary_answer"), llm_stage("summary"):
        return str(engine.query(user_question(question)))


def stream_summary(settings: Settings, question: str, texts: list[str]) -> Iterator[str]:
    """Like answer_summary, but stream the final call's text.

    Any earlier levels run inside query(); only the last call streams. The stage is set only
    while the query runs: a generator resumed across yields can run in another context, where
    resetting the context variable raises ValueError.
    """
    engine = summary_engine(_summary_llm(settings), texts, streaming=True)
    with llm_stage("summary"):
        response = engine.query(user_question(question))
    return _stream_text(response)


def _stream_text(response: object) -> Iterator[str]:
    """Yield the text pieces of a streaming response (or the whole text of a plain one)."""
    if isinstance(response, StreamingResponse):
        for delta in response.response_gen:
            if delta:
                yield delta
        return
    yield str(response)


def summary_model(settings: Settings) -> str:
    """Return the model that writes summary answers."""
    return settings.summary_answer_model or settings.gemini_model


def _summary_llm(settings: Settings) -> LLM:
    """Return the summary model with its own, longer timeout."""
    return build_llm(
        settings, model=summary_model(settings),
        thinking_level=settings.summary_thinking_level,
        timeout_ms=settings.summary_answer_timeout_ms,
    )


def _stream_deltas(llm: LLM, prompt: str) -> Iterator[str]:
    """Yield the answer's text pieces as the model streams one prompt (graph global search).

    The stage is set only while the stream is created: a generator resumed across yields can
    run in another context, where resetting the context variable raises ValueError.
    """
    with llm_stage("summary"):
        stream = llm.stream_complete(prompt)
    for response in stream:
        if response.delta:
            yield response.delta
