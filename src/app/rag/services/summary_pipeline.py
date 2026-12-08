"""The summary route: answer a whole-document question over every chunk of the document.

Summary questions need the whole document, not the top few passages. Every chunk of the named
document is loaded in document order (no cap) and LlamaIndex's SummaryIndex answers with
tree_summarize: the chunks are packed into as few prompts as the model's context window allows,
each prompt carries the question, and the partial answers are merged until one is left. When the
whole document fits in one prompt (usual with Gemini), that is a single model call. A plain
"summarize X" question is served from a stored generic summary (summary_cache.py). answer_summary
returns the text; stream_summary streams the last call.
"""

from collections.abc import Callable, Iterator
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from llama_index.core import PromptTemplate, SummaryIndex
from llama_index.core.base.response.schema import StreamingResponse
from llama_index.core.llms import LLM
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import TextNode

from app.config.settings import Settings
from app.db.database import Db
from app.db.document_summaries import cached_summary, store_summary
from app.guardrails.untrusted import user_question
from app.observability import get_logger
from app.observability.metrics import llm_stage, record_summary_cache
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import (
    GENERIC_SUMMARY_QUESTION,
    SUMMARY_FOCUS_PROMPT,
    SUMMARY_INSTRUCTIONS,
)
from app.rag.providers.llm import build_llm, json_chat
from app.rag.routing.classifier import document_for
from app.rag.storage.vectorstore import load_all_chunks, search_client
from app.rag.structured.table_ingest import is_table_file
from app.schema.models import Answer, DocumentSummary, RouteDecision, SummaryFocus
from app.utils.chat_stream import raise_in_stream
from app.utils.fingerprint import fingerprint_parts

logger = get_logger(__name__)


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
    with search_client(settings) as client:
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
    engine = summary_engine(summary_llm(settings), texts, streaming=False)
    with timed_stage("summary_answer"), llm_stage("summary"):
        return str(engine.query(user_question(question)))


def stream_summary(settings: Settings, question: str, texts: list[str]) -> Iterator[str]:
    """Like answer_summary, but stream the final call's text.

    Any earlier levels run inside query(); only the last call streams. The stage is set only
    while the query runs: a generator resumed across yields can run in another context, where
    resetting the context variable raises ValueError.
    """
    engine = summary_engine(summary_llm(settings), texts, streaming=True)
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


def summary_llm(settings: Settings) -> LLM:
    """Return the summary model with its own, longer timeout."""
    return build_llm(
        settings, model=summary_model(settings),
        thinking_level=settings.summary_thinking_level,
        timeout_ms=settings.summary_answer_timeout_ms,
    )


# Bump when SUMMARY_INSTRUCTIONS or the summary pipeline changes, so stored summaries are rebuilt.
SUMMARY_VERSION = "2026-12-08.1"

Focus = Literal["off_topic", "generic", "focused"]


def summary_identity(texts: list[str], model: str) -> str:
    """Hash the chunk texts in order, the summary model, and the summary version."""
    return fingerprint_parts([SUMMARY_VERSION, model, *texts], separator="\0")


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
    db: Db, document_id: str, texts: list[str], model: str,
    summarize: Callable[[str], str],
) -> str:
    """Return the document's stored generic summary, writing and storing it on a miss.

    summarize answers one question over the texts (tree_summarize). A failed store is logged
    and the summary is still returned.
    """
    identity = summary_identity(texts, model)
    cached = cached_summary(db, document_id, identity)
    record_summary_cache(hit=cached is not None)
    if cached is not None:
        logger.info("summary_cache_hit", document_id=document_id)
        return cached
    text = summarize(GENERIC_SUMMARY_QUESTION)
    try:
        store_summary(db, document_id, identity, model, text)
    except Exception:
        logger.exception("summary_store_failed", document_id=document_id)
    return text


NO_READY_DOCUMENTS = "There are no ready documents to summarize."


NAME_A_DOCUMENT = "Summaries cover one document at a time. Name the document to summarize:"


SUMMARY_NO_TEXT = "No text was found in {filename} to summarize."


SUMMARY_FAILED = "The summary of {filename} failed ({error}). Try again shortly."


def answer_summary_route(
    db: Db, settings: Settings, collection_id: UUID, decision: RouteDecision,
    documents: list[DocumentSummary], question: str,
) -> Answer | None:
    """Summarize the document the router named, or ask the user to name one.

    None when the question is not about that document, so document search answers it (BRD02,
    BRD10: cross-document questions were refused; 2026-12-08); a truly off-topic question is
    refused there by OFF_TOPIC_RULE. Raises a 502 when the summary call fails.
    """
    document = document_for(decision, documents)
    if document is None:
        return Answer(answer=_document_prompt(documents), sources=[], retrieved_contexts=None)
    focus = summary_focus(settings, question, document.filename)
    if focus == "off_topic":
        logger.info("summary_not_about_document", filename=document.filename)
        return None
    texts = _document_texts(settings, document.document_id)
    if not texts:
        text = SUMMARY_NO_TEXT.format(filename=document.filename)
        return Answer(answer=text, sources=[], retrieved_contexts=None)
    try:
        text = _summary_text(db, settings, document.document_id, question, texts, focus)
    except Exception as error:  # no hybrid fallback: a failed summary is reported as one
        logger.exception("summary_answer_failed")
        detail = SUMMARY_FAILED.format(filename=document.filename, error=type(error).__name__)
        raise HTTPException(status_code=502, detail=detail) from error
    return Answer(answer=f"## {document.filename}\n\n{text}", sources=[], retrieved_contexts=None)


def _summary_text(
    db: Db, settings: Settings, document_id: str, question: str,
    texts: list[str], focus: Focus,
) -> str:
    """Answer a summary question: the stored generic summary, or tree_summarize for a focus."""
    if focus != "generic":
        return answer_summary(settings, question, texts)
    return generic_summary(
        db, document_id, texts, summary_model(settings),
        lambda generic: answer_summary(settings, generic, texts),
    )


def stream_summary_route(
    db: Db, settings: Settings, collection_id: UUID, decision: RouteDecision,
    documents: list[DocumentSummary], question: str,
) -> Iterator[str] | None:
    """Stream the summary of the named document: heading, then the summary text.

    A question about another work or topic returns None with no summary call, so the document
    chat path answers it (and refuses a truly off-topic one). A generic question is answered
    from the stored summary (written first on a miss) and sent as one piece; a focused question
    streams tree_summarize's last call. A failed summary call is streamed as a 502 error (no
    fallback to document search).
    """
    document = document_for(decision, documents)
    if document is None:
        return iter([_document_prompt(documents)])
    focus = summary_focus(settings, question, document.filename)
    if focus == "off_topic":
        logger.info("summary_not_about_document", filename=document.filename)
        return None
    texts = _document_texts(settings, document.document_id)
    if not texts:
        return iter([SUMMARY_NO_TEXT.format(filename=document.filename)])
    try:
        return _summary_deltas(db, settings, document, question, texts, focus)
    except Exception as error:  # no hybrid fallback: a failed summary is reported as one
        logger.exception("summary_answer_failed")
        detail = SUMMARY_FAILED.format(filename=document.filename, error=type(error).__name__)
        return raise_in_stream(HTTPException(status_code=502, detail=detail))


def _summary_deltas(
    db: Db, settings: Settings, document: DocumentSummary, question: str,
    texts: list[str], focus: Focus,
) -> Iterator[str]:
    """Return the heading and summary text: the stored generic one, or a streamed focused one."""
    heading = f"## {document.filename}\n\n"
    if focus == "generic":
        text = generic_summary(
            db, document.document_id, texts, summary_model(settings),
            lambda generic: answer_summary(settings, generic, texts),
        )
        return iter([heading, text])
    return _framed(heading, stream_summary(settings, question, texts), "")


def _document_texts(settings: Settings, document_id: str) -> list[str]:
    """Return every chunk text of the document in order ([] when there is none or the read
    fails)."""
    try:
        return load_document_texts(settings, document_id)
    except Exception:
        logger.exception("summary_chunks_failed", document_id=document_id)
        return []


def _framed(head: str, deltas: Iterator[str], tail: str) -> Iterator[str]:
    """Yield the head, every delta, then the tail when there is one."""
    yield head
    yield from deltas
    if tail:
        yield tail


def _document_prompt(documents: list[DocumentSummary]) -> str:
    """List the ready text documents so the user can name one to summarize (never a table)."""
    texts = [doc for doc in documents if not is_table_file(doc.filename)]
    if not texts:
        return NO_READY_DOCUMENTS
    lines = [f"{number}. {doc.filename}" for number, doc in enumerate(texts, start=1)]
    return "\n".join([NAME_A_DOCUMENT, *lines])
