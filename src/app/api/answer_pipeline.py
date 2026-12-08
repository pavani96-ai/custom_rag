"""Answer pipeline: scoped search, reranking, cited answers, and streamed chat turns.

Route handlers call these functions after they check the collection and resolve its workspace.
Functions here raise HTTPException for upstream failures; a later step can turn those into
domain errors that routes map to HTTP.
"""

from collections.abc import Generator, Iterator
from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg
from fastapi import HTTPException
from google.auth.exceptions import GoogleAuthError
from google.genai import errors
from httpx import RequestError
from llama_index.llms.google_genai import GoogleGenAI

from app.config.settings import Settings
from app.db.conversations import (
    all_messages,
    collection_prompt_settings,
    conversation_title,
    create_conversation,
    save_turn,
)
from app.db.database import Db, connect_db
from app.guardrails.leaks import has_leak
from app.guardrails.refusals import ANSWER_REFUSAL
from app.observability import get_logger
from app.observability.metrics import (
    record_first_token,
    record_provider_error,
    record_query_route,
)
from app.observability.tracing import StageClock, timed_stage
from app.rag.memory.memory import (
    PostgresChatStore,
    record_turn,
    seed_memory,
    split_memory,
)
from app.rag.prompts.prompts import (
    GENERATION_UNAVAILABLE,
    INVALID_CITED_ANSWER,
    SAVE_FAILED,
    STATUS_WRITING_FROM_PASSAGES,
    STREAM_INSTRUCTION,
    with_style,
)
from app.rag.providers.embedder import Embedder
from app.rag.services.hybrid_pipeline import _answer_llm, answer_deltas, retrieve_for_question
from app.schema.models import (
    AskIn,
    ChatIn,
    CitedPassage,
    SearchIn,
)
from app.utils.chat_stream import (
    ChatStatus,
    CitationMarkerFilter,
    build_contents,
    citations_are_valid,
    cited_ids,
    cited_passages,
    sse_frame,
    strip_citation_markers,
)

logger = get_logger(__name__)


def resolve_conversation(
    db: Db, body: ChatIn, collection_id: UUID, workspace_id: str, user_id: UUID,
) -> UUID:
    """Return the conversation to continue, or create one for a first turn. 404 if unknown."""
    if body.conversation_id is None:
        return _create_conversation(db, body, collection_id, workspace_id, user_id)
    if conversation_title(db, body.conversation_id, collection_id, user_id) is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    return body.conversation_id


def _create_conversation(
    db: Db, body: ChatIn, collection_id: UUID, workspace_id: str, user_id: UUID,
) -> UUID:
    """Create a conversation titled from the first question and return its ID."""
    conversation_id = uuid4()
    create_conversation(
        db, conversation_id=conversation_id, workspace_id=workspace_id,
        collection_id=collection_id, user_id=user_id, title=body.query[:80],
    )
    return conversation_id


def persist_turn(
    settings: Settings, conversation_id: UUID, question: str, answer: str, citations: list[dict]
) -> str:
    """Save one completed turn, then update conversation memory. A memory failure is logged."""
    with connect_db(settings.database_url) as db:
        message_id = save_turn(
            db, conversation_id=conversation_id, question=question, answer=answer,
            citations=citations,
        )
    _record_memory_safely(settings, conversation_id, question, answer)
    return message_id


def _record_memory_safely(
    settings: Settings, conversation_id: UUID, question: str, answer: str
) -> None:
    """Update the conversation's memory. A failure clears it, so the next read reseeds it."""
    try:
        record_turn(settings, conversation_id, question, answer)
    except (psycopg.Error, errors.APIError, GoogleAuthError, RequestError, HTTPException) as caught:
        logger.warning(
            "conversation_memory_failed", conversation_id=str(conversation_id),
            error_type=type(caught).__name__,
        )


def turn_events(
    *, llm: GoogleGenAI | None, settings: Settings, conversation_id: UUID, question: str,
    contents: str, sources: list[CitedPassage], instruction: str, clock: StageClock | None = None,
) -> Iterator[str]:
    """Stream one answer as server-sent events, then save the turn only if its citations hold."""
    clock = clock or StageClock()
    yield sse_frame("conversation", {"conversation_id": str(conversation_id)})
    if sources:
        yield sse_frame("status", {"text": writing_status(sources)})
    try:
        raw = yield from _stream_deltas(llm, contents, sources, instruction, clock)
    except (errors.APIError, GoogleAuthError, RequestError) as caught:
        record_provider_error("gemini", caught)
        yield sse_frame("error", {"detail": GENERATION_UNAVAILABLE})
        return
    _log_chat_timing(conversation_id, clock, "hybrid")
    yield from _finish_turn(settings, conversation_id, question, raw, sources)


def writing_status(sources: list[CitedPassage]) -> str:
    """Name how many passages from how many documents the answer is written from."""
    documents = len({source.passage.document_id for source in sources})
    return STATUS_WRITING_FROM_PASSAGES.format(
        passages=_counted_noun(len(sources), "passage"),
        documents=_counted_noun(documents, "document"),
    )


def _counted_noun(count: int, noun: str) -> str:
    """Return "1 passage" or "3 passages"."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _log_chat_timing(conversation_id: UUID, clock: StageClock, route: str) -> None:
    """Log how long retrieval and the first visible token took, with the route that answered.

    The clock starts when the chat request arrives, so the times include the rewrite and the
    router. No question or answer text is logged.
    """
    first_token_ms = clock.elapsed_ms("first_token")
    logger.info(
        "chat_timing", conversation_id=str(conversation_id), route=route,
        retrieval_ms=clock.elapsed_ms("retrieval"), first_token_ms=first_token_ms,
    )
    if first_token_ms is not None:
        record_first_token(first_token_ms, route)


def _stream_deltas(
    llm: GoogleGenAI | None, contents: str, sources: list[CitedPassage], instruction: str,
    clock: StageClock,
) -> Generator[str, None, str]:
    """Stream text deltas as SSE frames and return the full raw answer text."""
    parts: list[str] = []
    marker_filter = CitationMarkerFilter()
    with timed_stage("generation"):
        for delta in answer_deltas(llm, contents, sources, instruction):
            parts.append(delta)
            visible = marker_filter.feed(delta)
            if visible:
                clock.mark("first_token")
                yield sse_frame("delta", {"text": visible})
    tail = marker_filter.flush()
    if tail:
        clock.mark("first_token")
        yield sse_frame("delta", {"text": tail})
    return "".join(parts)


def _finish_turn(
    settings: Settings, conversation_id: UUID, question: str, raw_answer: str,
    sources: list[CitedPassage],
) -> Iterator[str]:
    """Validate the citations on the raw answer, then save the cleaned text and send it."""
    ids = cited_ids(raw_answer)
    if not raw_answer.strip() or not citations_are_valid(ids, len(sources)):
        yield sse_frame("error", {"detail": INVALID_CITED_ANSWER})
        return
    answer = strip_citation_markers(raw_answer)
    citations = [passage.model_dump(mode="json") for passage in cited_passages(sources, ids)]
    if has_leak(answer):
        answer, citations = ANSWER_REFUSAL, []
    try:
        with timed_stage("persist_turn"):
            message_id = persist_turn(settings, conversation_id, question, answer, citations)
    except psycopg.Error:
        yield sse_frame("error", {"detail": SAVE_FAILED})
        return
    yield sse_frame("done", {"message_id": message_id, "answer": answer, "citations": citations})


def _open_turn(
    db: Db, body: ChatIn, collection_id: UUID, workspace_id: str,
    settings: Settings, user_id: UUID,
) -> tuple[UUID, list[dict], str]:
    """Return the turn's conversation ID, recent history, and summary from conversation memory.

    A new conversation has no earlier messages and no summary. A missing working copy is
    reseeded from the committed transcript first.
    """
    conversation_id = resolve_conversation(db, body, collection_id, workspace_id, user_id)
    if body.conversation_id is None:
        return conversation_id, [], ""
    store = PostgresChatStore(database_url=settings.database_url)
    key = str(conversation_id)
    if not store.get_messages(key):
        rows = all_messages(db, conversation_id)
        if rows:
            seed_memory(settings, conversation_id, rows)
    summary, history = split_memory(store.get_messages(key))
    return conversation_id, history, summary


@dataclass(frozen=True)
class ChatTurn:
    """An opened chat turn: its conversation, recent messages, and summary of older ones."""

    conversation_id: UUID
    history: list[dict[str, str]]
    summary: str


def open_chat_turn(
    db: Db, body: ChatIn, collection_id: UUID, workspace_id: str,
    settings: Settings, user_id: UUID,
) -> ChatTurn:
    """Open the turn's conversation (creating it for a first question) and load its memory."""
    with timed_stage("open_turn"):
        conversation_id, history, summary = _open_turn(
            db, body, collection_id, workspace_id, settings, user_id
        )
    return ChatTurn(conversation_id, history, summary)


def ask_history(
    db: Db, settings: Settings, body: AskIn, collection_id: UUID, user_id: UUID,
) -> tuple[list[dict[str, str]], str]:
    """Return the earlier messages and summary an /ask follow-up refers to. Never writes.

    Sent history is used as it is. A conversation ID must be the caller's conversation in this
    collection (404 otherwise); its memory is read, or its transcript when memory is empty.
    """
    if body.history:
        return [message.model_dump() for message in body.history], ""
    if body.conversation_id is None:
        return [], ""
    if conversation_title(db, body.conversation_id, collection_id, user_id) is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    stored = PostgresChatStore(database_url=settings.database_url).get_messages(
        str(body.conversation_id)
    )
    if not stored:
        return all_messages(db, body.conversation_id), ""
    summary, history = split_memory(stored)
    return history, summary


def chat_events(
    db: Db, embedder: Embedder, collection_id: UUID, workspace_id: str,
    body: ChatIn, settings: Settings, user_id: UUID, *, turn: ChatTurn | None = None,
    search_query: str | None = None, multihop: bool = False, clock: StageClock | None = None,
    search: SearchIn | None = None,
) -> Iterator[str]:
    """Prepare one chat turn (conversation, history, retrieval, model) and return its events.

    turn is the already opened turn, if any. search_query is the question passages are
    searched for (a rewritten follow-up); the model still sees the user's own words. clock is
    the request's clock, started when the request arrived; without one a new clock starts here.
    multihop (from the router) makes the graph branch read more chunks; search holds the
    router's other search choices (spread, named document).
    """
    clock = clock or StageClock()
    turn = turn or open_chat_turn(db, body, collection_id, workspace_id, settings, user_id)
    record_query_route("chat")
    query = search_query or body.query
    sources = retrieve_for_question(
        db, embedder, collection_id, query, settings, multihop, search
    )
    clock.mark("retrieval")
    question = _with_standalone(body.query, query)
    return turn_events(
        llm=_answer_llm(settings) if sources else None,
        instruction=with_style(STREAM_INSTRUCTION, collection_prompt_settings(db, collection_id)),
        settings=settings, conversation_id=turn.conversation_id, question=body.query,
        contents=build_contents(question, turn.history, sources, turn.summary), sources=sources,
        clock=clock,
    )


def _with_standalone(question: str, standalone: str) -> str:
    """Return the question, followed by its rewritten form when the rewrite changed it."""
    if standalone == question:
        return question
    return f"{question}\n(Read as: {standalone})"


def routed_chat_events(
    db: Db, collection_id: UUID, workspace_id: str, body: ChatIn,
    settings: Settings, user_id: UUID, deltas: Iterator[str | ChatStatus], *,
    turn: ChatTurn | None = None, route: str = "sql", clock: StageClock | None = None,
) -> Iterator[str]:
    """Stream a routed answer (table, summary, or multistep) as one chat turn and save it.

    The answer is sent without passage citations: its citation markers are removed, because
    the part answers number their passages separately. The conversation is opened before the
    response starts (here, unless turn is given), because the request's database connection
    closes once the route returns. route labels the first-token time; clock is the request's
    clock, started when the request arrived.
    """
    turn = turn or open_chat_turn(db, body, collection_id, workspace_id, settings, user_id)
    return _routed_turn_events(
        settings, turn.conversation_id, body.query, deltas, route, clock or StageClock()
    )


def _routed_turn_events(
    settings: Settings, conversation_id: UUID, question: str, deltas: Iterator[str | ChatStatus],
    route: str, clock: StageClock,
) -> Iterator[str]:
    """Stream the routed answer's deltas, then save the turn if its text is valid."""
    yield sse_frame("conversation", {"conversation_id": str(conversation_id)})
    try:
        raw = yield from _stream_visible(deltas, clock)
    except (errors.APIError, GoogleAuthError, RequestError) as caught:
        record_provider_error("gemini", caught)
        yield sse_frame("error", {"detail": GENERATION_UNAVAILABLE})
        return
    except HTTPException as caught:  # a failed table query, plan, or summary: no fallback
        yield sse_frame("error", {"detail": caught.detail})
        return
    _log_chat_timing(conversation_id, clock, route)
    yield from _finish_turn(settings, conversation_id, question, raw, [])


def _stream_visible(
    deltas: Iterator[str | ChatStatus], clock: StageClock
) -> Generator[str, None, str]:
    """Send each delta as an SSE frame without citation markers, and return the visible text.

    A ChatStatus note is sent as a status event; it is not answer text and does not count as
    the first token. The first text frame sent marks first_token on the clock.
    """
    marker_filter = CitationMarkerFilter()
    visible_parts: list[str] = []
    for delta in deltas:
        if isinstance(delta, ChatStatus):
            yield sse_frame("status", {"text": delta.text})
            continue
        visible = marker_filter.feed(delta)
        if visible:
            clock.mark("first_token")
            visible_parts.append(visible)
            yield sse_frame("delta", {"text": visible})
    tail = marker_filter.flush()
    if tail:
        clock.mark("first_token")
        visible_parts.append(tail)
        yield sse_frame("delta", {"text": tail})
    return "".join(visible_parts)
