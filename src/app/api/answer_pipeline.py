"""Answer pipeline: scoped search, reranking, cited answers, and streamed chat turns.

Route handlers call these functions after they check the collection and resolve its workspace.
Functions here raise HTTPException for upstream failures; a later step can turn those into
domain errors that routes map to HTTP.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg
from fastapi import HTTPException
from llama_index.core.llms import LLM

from app.config.settings import Settings
from app.db import conversations
from app.db.database import AsyncDb, connect_async_db
from app.guardrails.rails import answer_refused
from app.guardrails.refusals import ANSWER_REFUSAL
from app.observability import metrics
from app.observability.logs import get_logger
from app.observability.tracing import StageClock, timed_stage
from app.rag.memory import memory
from app.rag.prompts import prompts
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import GENERATION_ERRORS
from app.rag.services import hybrid_pipeline
from app.rag.services.hybrid_pipeline import _answer_llm, answer_deltas, retrieve_for_question
from app.schema import models
from app.utils import chat_stream
from app.utils.pii import mask_pii

logger = get_logger(__name__)


def mask_request[T: models.SearchIn | models.ChatIn](body: T, settings: Settings) -> T:
    """Return the request with personal data masked in its question and in the earlier messages
    a follow-up carries (MASK_PII), so the search, the models, the stored conversation, and the
    traces only ever see placeholders. Logs the kinds and counts, never the text."""
    if not settings.mask_pii:
        return body
    found: dict[str, int] = {}
    query, counts = mask_pii(body.query)
    update: dict[str, object] = {"query": query}
    messages = []
    for message in getattr(body, "history", []):
        content, more = mask_pii(message.content)
        messages.append(message.model_copy(update={"content": content}))
        for kind, count in more.items():
            found[kind] = found.get(kind, 0) + count
    if messages:
        update["history"] = messages
    for kind, count in counts.items():
        found[kind] = found.get(kind, 0) + count
    if found:
        logger.info("pii_masked", kinds=sorted(found), count=sum(found.values()))
    return body.model_copy(update=update)


async def resolve_conversation(
    db: AsyncDb, body: models.ChatIn, collection_id: UUID, workspace_id: str, user_id: UUID,
) -> UUID:
    """Return the conversation to continue, or create one for a first turn. 404 if unknown."""
    if body.conversation_id is None:
        return await _create_conversation(db, body, collection_id, workspace_id, user_id)
    if await conversations.conversation_title(
        db, body.conversation_id, collection_id, user_id
    ) is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    return body.conversation_id


async def _create_conversation(
    db: AsyncDb, body: models.ChatIn, collection_id: UUID, workspace_id: str, user_id: UUID,
) -> UUID:
    """Create a conversation titled from the first question and return its ID."""
    conversation_id = uuid4()
    await conversations.create_conversation(
        db, conversation_id=conversation_id, workspace_id=workspace_id,
        collection_id=collection_id, user_id=user_id, title=body.query[:80],
    )
    return conversation_id


async def persist_turn(
    settings: Settings, conversation_id: UUID, question: str, answer: str, citations: list[dict]
) -> str:
    """Save one completed turn, then update conversation memory. A memory failure is logged."""
    async with connect_async_db(settings.database_url) as db:
        message_id = await conversations.save_turn(
            db, conversation_id=conversation_id, question=question, answer=answer,
            citations=citations,
        )
    await _record_memory_safely(settings, conversation_id, question, answer)
    return message_id


async def _record_memory_safely(
    settings: Settings, conversation_id: UUID, question: str, answer: str
) -> None:
    """Update the conversation's memory. A failure clears it, so the next read reseeds it."""
    try:
        await memory.record_turn(settings, conversation_id, question, answer)
    except (psycopg.Error, HTTPException, *GENERATION_ERRORS) as caught:
        logger.warning(
            "conversation_memory_failed", conversation_id=str(conversation_id),
            error_type=type(caught).__name__,
        )


async def turn_events(
    *, llm: LLM | None, settings: Settings, conversation_id: UUID, question: str,
    contents: str, sources: list[models.CitedPassage], instruction: str,
    clock: StageClock | None = None, empty_reply: str = prompts.INSUFFICIENT_EVIDENCE,
) -> AsyncIterator[str]:
    """Stream one answer as server-sent events, then save the turn only if its citations hold."""
    clock = clock or StageClock()
    yield chat_stream.sse_frame("conversation", {"conversation_id": str(conversation_id)})
    if sources:
        yield chat_stream.sse_frame("status", {"text": writing_status(sources)})
    parts: list[str] = []
    try:
        async for frame in _stream_deltas(
        llm, contents, sources, instruction, clock, parts, empty_reply
    ):
            yield frame
    except GENERATION_ERRORS as caught:
        metrics.record_provider_error("gemini", caught)
        yield chat_stream.sse_frame("error", {"detail": prompts.GENERATION_UNAVAILABLE})
        return
    first_token_ms = clock.elapsed_ms("first_token")
    logger.info(
        "chat_timing", conversation_id=str(conversation_id), route="hybrid",
        retrieval_ms=clock.elapsed_ms("retrieval"), first_token_ms=first_token_ms,
    )
    if first_token_ms is not None:
        metrics.record_first_token(first_token_ms, "hybrid")
    async for frame in _finish_turn(
        settings, conversation_id, question, "".join(parts), sources, "hybrid"
    ):
        yield frame


def writing_status(sources: list[models.CitedPassage]) -> str:
    """Name how many passages from how many documents the answer is written from."""
    documents = len({source.passage.document_id for source in sources})
    return prompts.STATUS_WRITING_FROM_PASSAGES.format(
        passages=_counted_noun(len(sources), "passage"),
        documents=_counted_noun(documents, "document"),
    )


def _counted_noun(count: int, noun: str) -> str:
    """Return "1 passage" or "3 passages"."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


async def _stream_deltas(
    llm: LLM | None, contents: str, sources: list[models.CitedPassage], instruction: str,
    clock: StageClock, parts: list[str], empty_reply: str,
) -> AsyncIterator[str]:
    """Stream text deltas as SSE frames; every raw delta is also added to `parts`."""
    marker_filter = chat_stream.CitationMarkerFilter()
    with timed_stage("generation"):
        async for delta in answer_deltas(
            llm, contents, sources, instruction, empty_reply
        ):
            parts.append(delta)
            visible = marker_filter.feed(delta)
            if visible:
                clock.mark("first_token")
                yield chat_stream.sse_frame("delta", {"text": visible})
    tail = marker_filter.flush()
    if tail:
        clock.mark("first_token")
        yield chat_stream.sse_frame("delta", {"text": tail})


async def _finish_turn(
    settings: Settings, conversation_id: UUID, question: str, raw_answer: str,
    sources: list[models.CitedPassage], route: str,
) -> AsyncIterator[str]:
    """Validate the citations on the raw answer, check it as /ask does, save and send it.

    The text has already streamed by now, so a refusal reaches the client as the `done` event's
    answer, which replaces it.
    """
    ids = chat_stream.cited_ids(raw_answer)
    if not raw_answer.strip() or not chat_stream.citations_are_valid(ids, len(sources)):
        yield chat_stream.sse_frame("error", {"detail": prompts.INVALID_CITED_ANSWER})
        return
    answer = chat_stream.strip_citation_markers(raw_answer)
    citations = [
        passage.model_dump(mode="json") for passage in chat_stream.cited_passages(sources, ids)
    ]
    if await answer_refused(settings, question, answer, route):
        answer, citations = ANSWER_REFUSAL, []
    try:
        with timed_stage("persist_turn"):
            message_id = await persist_turn(
                settings, conversation_id, question, answer, citations
            )
    except psycopg.Error:
        yield chat_stream.sse_frame("error", {"detail": prompts.SAVE_FAILED})
        return
    yield chat_stream.sse_frame(
        "done", {"message_id": message_id, "answer": answer, "citations": citations}
    )


async def _open_turn(
    db: AsyncDb, body: models.ChatIn, collection_id: UUID, workspace_id: str,
    settings: Settings, user_id: UUID,
) -> tuple[UUID, list[dict], str]:
    """Return the turn's conversation ID, recent history, and summary from conversation memory.

    A new conversation has no earlier messages and no summary. A missing working copy is
    reseeded from the committed transcript first.
    """
    conversation_id = await resolve_conversation(db, body, collection_id, workspace_id, user_id)
    if body.conversation_id is None:
        return conversation_id, [], ""
    store = memory.PostgresChatStore(database_url=settings.database_url)
    key = str(conversation_id)
    if not await store.aget_messages(key):
        rows = await conversations.all_messages(db, conversation_id)
        if rows:
            await memory.seed_memory(settings, conversation_id, rows)
    summary, history = memory.split_memory(await store.aget_messages(key))
    return conversation_id, history, summary


@dataclass(frozen=True)
class ChatTurn:
    """An opened chat turn: its conversation, recent messages, and summary of older ones."""

    conversation_id: UUID
    history: list[dict[str, str]]
    summary: str


async def open_chat_turn(
    db: AsyncDb, body: models.ChatIn, collection_id: UUID, workspace_id: str,
    settings: Settings, user_id: UUID,
) -> ChatTurn:
    """Open the turn's conversation (creating it for a first question) and load its memory."""
    with timed_stage("open_turn"):
        conversation_id, history, summary = await _open_turn(
            db, body, collection_id, workspace_id, settings, user_id
        )
    return ChatTurn(conversation_id, history, summary)


async def ask_history(
    db: AsyncDb, settings: Settings, body: models.AskIn, collection_id: UUID, user_id: UUID,
) -> tuple[list[dict[str, str]], str]:
    """Return the earlier messages and summary an /ask follow-up refers to. Never writes.

    Sent history is used as it is. A conversation ID must be the caller's conversation in this
    collection (404 otherwise); its memory is read, or its transcript when memory is empty.
    """
    if body.history:
        return [message.model_dump() for message in body.history], ""
    if body.conversation_id is None:
        return [], ""
    if await conversations.conversation_title(
        db, body.conversation_id, collection_id, user_id
    ) is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    store = memory.PostgresChatStore(database_url=settings.database_url)
    stored = await store.aget_messages(str(body.conversation_id))
    if not stored:
        return await conversations.all_messages(db, body.conversation_id), ""
    summary, history = memory.split_memory(stored)
    return history, summary


async def chat_events(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, workspace_id: str,
    body: models.ChatIn, settings: Settings, user_id: UUID, *, turn: ChatTurn | None = None,
    search_query: str | None = None, multihop: bool = False, clock: StageClock | None = None,
    search: models.SearchIn | None = None,
) -> AsyncIterator[str]:
    """Prepare one chat turn (conversation, history, retrieval, model) and return its events.

    turn is the already opened turn, if any. search_query is the question passages are
    searched for (a rewritten follow-up); the model still sees the user's own words. clock is
    the request's clock, started when the request arrived; without one a new clock starts here.
    multihop (from the router) makes the graph branch read more chunks; search holds the
    router's other search choices (multihop, named document).
    """
    clock = clock or StageClock()
    turn = turn or await open_chat_turn(db, body, collection_id, workspace_id, settings, user_id)
    query = search_query or body.query
    sources = await retrieve_for_question(
        db, embedder, collection_id, query, settings, multihop, search
    )
    clock.mark("retrieval")
    question = _with_standalone(body.query, query)
    empty_reply = prompts.INSUFFICIENT_EVIDENCE
    if not sources:
        empty_reply = await hybrid_pipeline.no_evidence_reply(db, collection_id, settings)
    return turn_events(
        llm=_answer_llm(settings) if sources else None,
        instruction=await hybrid_pipeline.answer_instruction(
            db, collection_id, settings, prompts.STREAM_INSTRUCTION,
            await conversations.collection_prompt_settings(db, collection_id),
        ),
        settings=settings, conversation_id=turn.conversation_id, question=body.query,
        contents=chat_stream.build_contents(
            question, turn.history, sources, turn.summary
        ), sources=sources,
        clock=clock, empty_reply=empty_reply,
    )


def _with_standalone(question: str, standalone: str) -> str:
    """Return the question, followed by its rewritten form when the rewrite changed it."""
    if standalone == question:
        return question
    return f"{question}\n(Read as: {standalone})"


async def routed_chat_events(
    db: AsyncDb, collection_id: UUID, workspace_id: str, body: models.ChatIn,
    settings: Settings, user_id: UUID, deltas: AsyncIterator[str | chat_stream.ChatStatus], *,
    turn: ChatTurn | None = None, route: str = "sql", clock: StageClock | None = None,
) -> AsyncIterator[str]:
    """Stream a routed answer (table, summary, or multistep) as one chat turn and save it.

    The answer is sent without passage citations: its citation markers are removed, because
    the part answers number their passages separately. The conversation is opened before the
    response starts (here, unless turn is given), because the request's database connection
    closes once the route returns. route labels the first-token time; clock is the request's
    clock, started when the request arrived.
    """
    turn = turn or await open_chat_turn(db, body, collection_id, workspace_id, settings, user_id)
    return _routed_turn_events(
        settings, turn.conversation_id, body.query, deltas, route, clock or StageClock()
    )


async def _routed_turn_events(
    settings: Settings, conversation_id: UUID, question: str,
    deltas: AsyncIterator[str | chat_stream.ChatStatus], route: str, clock: StageClock,
) -> AsyncIterator[str]:
    """Stream the routed answer's deltas, then save the turn if its text is valid."""
    yield chat_stream.sse_frame("conversation", {"conversation_id": str(conversation_id)})
    visible_parts: list[str] = []
    try:
        async for frame in _stream_visible(deltas, clock, visible_parts):
            yield frame
    except GENERATION_ERRORS as caught:
        metrics.record_provider_error("gemini", caught)
        yield chat_stream.sse_frame("error", {"detail": prompts.GENERATION_UNAVAILABLE})
        return
    except HTTPException as caught:  # a failed table query, plan, or summary: no fallback
        yield chat_stream.sse_frame("error", {"detail": caught.detail})
        return
    first_token_ms = clock.elapsed_ms("first_token")
    logger.info(
        "chat_timing", conversation_id=str(conversation_id), route=route,
        retrieval_ms=clock.elapsed_ms("retrieval"), first_token_ms=first_token_ms,
    )
    if first_token_ms is not None:
        metrics.record_first_token(first_token_ms, route)
    raw = "".join(visible_parts)
    async for frame in _finish_turn(settings, conversation_id, question, raw, [], route):
        yield frame


async def _stream_visible(
    deltas: AsyncIterator[str | chat_stream.ChatStatus], clock: StageClock, visible_parts: list[str]
) -> AsyncIterator[str]:
    """Send each delta as an SSE frame without citation markers; keep the visible text.

    A ChatStatus note is sent as a status event; it is not answer text and does not count as
    the first token. The first text frame sent marks first_token on the clock. The text that
    was sent is added to `visible_parts`.
    """
    marker_filter = chat_stream.CitationMarkerFilter()
    async for delta in deltas:
        if isinstance(delta, chat_stream.ChatStatus):
            yield chat_stream.sse_frame("status", {"text": delta.text})
            continue
        visible = marker_filter.feed(delta)
        if visible:
            clock.mark("first_token")
            visible_parts.append(visible)
            yield chat_stream.sse_frame("delta", {"text": visible})
    tail = marker_filter.flush()
    if tail:
        clock.mark("first_token")
        visible_parts.append(tail)
        yield chat_stream.sse_frame("delta", {"text": tail})
