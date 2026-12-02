"""Answer pipeline: scoped search, reranking, cited answers, and streamed chat turns.

Route handlers call these functions after they check the collection and resolve its workspace.
Functions here raise HTTPException for upstream failures; a later step can turn those into
domain errors that routes map to HTTP.
"""

import json
from collections.abc import Generator, Iterator
from contextlib import closing
from uuid import UUID, uuid4

import psycopg
from fastapi import HTTPException
from google.auth.exceptions import GoogleAuthError
from google.genai import errors
from httpx import RequestError
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatResponse
from llama_index.llms.google_genai import GoogleGenAI
from opensearchpy import OpenSearch, OpenSearchException
from pydantic import ValidationError

from app.config.settings import Settings
from app.db.collections import ready_document_ids
from app.db.conversations import (
    all_messages,
    collection_prompt_settings,
    conversation_title,
    create_conversation,
    save_turn,
)
from app.exception_handling.exceptions import EmbeddingError, RerankError
from app.observability import get_logger
from app.rag.memory.memory import (
    PostgresChatStore,
    record_turn,
    seed_memory,
    split_memory,
)
from app.rag.prompts.prompts import (
    INSUFFICIENT_EVIDENCE,
    STREAM_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    with_style,
)
from app.rag.providers.embedder import Embedder
from app.rag.providers.llm import JinaLlamaEmbedding, build_llm, make_messages
from app.rag.retrieval.retrieval import (
    fused_search,
    rerank_passages,
    to_passage,
)
from app.rag.storage.vectorstore import build_vector_store
from app.schema.models import (
    Answer,
    ChatIn,
    CitedPassage,
    GeneratedAnswer,
    Passage,
    SearchIn,
)
from app.utils.chat import (
    CitationMarkerFilter,
    build_contents,
    citations_are_valid,
    cited_ids,
    cited_passages,
    sse_frame,
    stream_answer,
    strip_citation_markers,
)

logger = get_logger(__name__)

GENERATION_UNAVAILABLE = "Gemini generation is unavailable."
SEARCH_UNAVAILABLE = "Search service unavailable."
SAVE_FAILED = "The answer could not be saved."
INVALID_CITED_ANSWER = "Gemini returned an invalid cited answer."


GENERATION_UNAVAILABLE = "Gemini generation is unavailable."


SAVE_FAILED = "The answer could not be saved."


INVALID_CITED_ANSWER = "Gemini returned an invalid cited answer."


SEARCH_UNAVAILABLE = "Search service unavailable."


def search_passages(
    conn: psycopg.Connection,
    collection_id: UUID,
    body: SearchIn,
    embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Rank passages from ready documents in the collection. 503 when search is unavailable."""
    document_ids = ready_document_ids(conn, collection_id)
    if not document_ids:
        return []
    try:
        return _run_search(str(collection_id), document_ids, body, embedder, settings)
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OpenSearchException as exc:
        raise HTTPException(status_code=503, detail=SEARCH_UNAVAILABLE) from exc


def _run_search(
    collection_id: str,
    document_ids: list[str],
    body: SearchIn,
    embedder: Embedder,
    settings: Settings,
) -> list[Passage]:
    """Open the search client, run the vector and BM25 branches, and return fused passages."""
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=30)) as client:
        store = build_vector_store(client, embedder.dimension, settings)
        index = VectorStoreIndex.from_vector_store(
            store,
            embed_model=JinaLlamaEmbedding(embedder, embedder, settings.embed_batch_size),
        )
        matches = fused_search(
            index, client, collection_id, document_ids, body.top_k, body.query, settings
        )
    return [to_passage(match) for match in matches]


def rerank_sources(
    passages: list[Passage], query: str, top_n: int, settings: Settings
) -> list[CitedPassage]:
    """Rerank passages for citation. Empty input gives no sources. 503 when reranking fails."""
    if not passages:
        return []
    candidate_ids = [str(passage.chunk_id) for passage in passages]
    try:
        ranked = rerank_passages(passages, query, top_n, settings)
    except RerankError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info(
        "rerank_candidates",
        candidate_chunk_ids=candidate_ids,
        reranked_chunk_ids=[str(source.passage.chunk_id) for source in ranked],
    )
    return ranked


def generate_answer(
    conn: psycopg.Connection,
    collection_id: UUID,
    question: str,
    sources: list[CitedPassage],
    settings: Settings,
) -> GeneratedAnswer:
    """Ask Gemini for a structured, cited answer. 502 when the reply does not parse."""
    preferences = collection_prompt_settings(conn, collection_id)
    response = _call_structured_llm(settings, preferences, question, sources)
    try:
        return GeneratedAnswer.model_validate_json(response.message.content or "")
    except ValidationError:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid answer.") from None


def _call_structured_llm(
    settings: Settings,
    preferences: dict,
    question: str,
    sources: list[CitedPassage],
) -> ChatResponse:
    """Send the question and passages to Gemini with a JSON response schema."""
    try:
        return build_llm(settings).chat(
            make_messages(
                with_style(SYSTEM_INSTRUCTION, preferences), _question_payload(question, sources)
            ),
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": GeneratedAnswer,
            },
        )
    except (errors.APIError, GoogleAuthError, RequestError) as exc:
        raise HTTPException(status_code=503, detail=GENERATION_UNAVAILABLE) from exc


def _question_payload(question: str, sources: list[CitedPassage]) -> str:
    """Serialize the question and numbered passages as the model's user message."""
    return json.dumps(
        {
            "question": question,
            "passages": [
                {"source_id": source.source_id, "text": source.passage.text} for source in sources
            ],
        }
    )


def answer_from_generated(
    generated: GeneratedAnswer, sources: list[CitedPassage], include_contexts: bool
) -> Answer:
    """Check the citations in a generated answer and build the response."""
    retrieved_contexts = sources if include_contexts else None
    source_ids = list(dict.fromkeys(generated.source_ids))
    if not source_ids:
        return Answer(
            answer=INSUFFICIENT_EVIDENCE, sources=[], retrieved_contexts=retrieved_contexts
        )
    valid_sources = all(1 <= index <= len(sources) for index in source_ids)
    if not generated.answer.strip() or not valid_sources:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid cited answer.")
    return Answer(
        answer=strip_citation_markers(generated.answer),
        sources=[sources[index - 1] for index in source_ids],
        retrieved_contexts=retrieved_contexts,
    )


def resolve_conversation(
    conn: psycopg.Connection,
    body: ChatIn,
    collection_id: UUID,
    workspace_id: str,
    user_id: UUID,
) -> UUID:
    """Return the conversation to continue, or create one for a first turn. 404 if unknown."""
    if body.conversation_id is None:
        return _create_conversation(conn, body, collection_id, workspace_id, user_id)
    if conversation_title(conn, body.conversation_id, collection_id, user_id) is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    return body.conversation_id


def _create_conversation(
    conn: psycopg.Connection,
    body: ChatIn,
    collection_id: UUID,
    workspace_id: str,
    user_id: UUID,
) -> UUID:
    """Create a conversation titled from the first question and return its ID."""
    conversation_id = uuid4()
    create_conversation(
        conn,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        collection_id=collection_id,
        user_id=user_id,
        title=body.query[:80],
    )
    return conversation_id


def retrieve_for_question(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    query: str,
    settings: Settings,
) -> list[CitedPassage]:
    """Return the reranked passages that may support an answer. Empty when nothing matched."""
    passages = search_passages(
        conn, collection_id, SearchIn(query=query, top_k=20), embedder, settings
    )
    return rerank_sources(passages, query, 5, settings)


def answer_deltas(
    llm: GoogleGenAI | None, contents: str, sources: list[CitedPassage], instruction: str
) -> Iterator[str]:
    """Yield answer text. With no passages there is nothing to send to the model."""
    if not sources or llm is None:
        yield INSUFFICIENT_EVIDENCE
        return
    yield from stream_answer(llm, contents, instruction)


def persist_turn(
    settings: Settings, conversation_id: UUID, question: str, answer: str, citations: list[dict]
) -> str:
    """Save one completed turn, then update conversation memory. A memory failure is logged."""
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        message_id = save_turn(
            conn,
            conversation_id=conversation_id,
            question=question,
            answer=answer,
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
            "conversation_memory_failed",
            conversation_id=str(conversation_id),
            error_type=type(caught).__name__,
        )


def turn_events(
    *,
    llm: GoogleGenAI | None,
    settings: Settings,
    conversation_id: UUID,
    question: str,
    contents: str,
    sources: list[CitedPassage],
    instruction: str,
) -> Iterator[str]:
    """Stream one answer as server-sent events, then save the turn only if its citations hold."""
    yield sse_frame("conversation", {"conversation_id": str(conversation_id)})
    try:
        raw = yield from _stream_deltas(llm, contents, sources, instruction)
    except (errors.APIError, GoogleAuthError, RequestError):
        yield sse_frame("error", {"detail": GENERATION_UNAVAILABLE})
        return
    yield from _finish_turn(settings, conversation_id, question, raw, sources)


def _stream_deltas(
    llm: GoogleGenAI | None, contents: str, sources: list[CitedPassage], instruction: str
) -> Generator[str, None, str]:
    """Stream text deltas as SSE frames and return the full raw answer text."""
    parts: list[str] = []
    marker_filter = CitationMarkerFilter()
    for delta in answer_deltas(llm, contents, sources, instruction):
        parts.append(delta)
        visible = marker_filter.feed(delta)
        if visible:
            yield sse_frame("delta", {"text": visible})
    tail = marker_filter.flush()
    if tail:
        yield sse_frame("delta", {"text": tail})
    return "".join(parts)


def _finish_turn(
    settings: Settings,
    conversation_id: UUID,
    question: str,
    raw_answer: str,
    sources: list[CitedPassage],
) -> Iterator[str]:
    """Validate the citations on the raw answer, then save the cleaned text and send it."""
    ids = cited_ids(raw_answer)
    if not raw_answer.strip() or not citations_are_valid(ids, len(sources)):
        yield sse_frame("error", {"detail": INVALID_CITED_ANSWER})
        return
    answer = strip_citation_markers(raw_answer)
    citations = [passage.model_dump(mode="json") for passage in cited_passages(sources, ids)]
    try:
        message_id = persist_turn(settings, conversation_id, question, answer, citations)
    except psycopg.Error:
        yield sse_frame("error", {"detail": SAVE_FAILED})
        return
    yield sse_frame("done", {"message_id": message_id, "answer": answer, "citations": citations})


def _open_turn(
    conn: psycopg.Connection,
    body: ChatIn,
    collection_id: UUID,
    workspace_id: str,
    settings: Settings,
    user_id: UUID,
) -> tuple[UUID, list[dict], str]:
    """Return the turn's conversation ID, recent history, and summary from conversation memory.

    A new conversation has no earlier messages and no summary. A missing working copy is
    reseeded from the committed transcript first.
    """
    conversation_id = resolve_conversation(conn, body, collection_id, workspace_id, user_id)
    if body.conversation_id is None:
        return conversation_id, [], ""
    store = PostgresChatStore(database_url=settings.database_url)
    key = str(conversation_id)
    if not store.get_messages(key):
        rows = all_messages(conn, conversation_id)
        if rows:
            seed_memory(settings, conversation_id, rows)
    summary, history = split_memory(store.get_messages(key))
    return conversation_id, history, summary


def chat_events(
    conn: psycopg.Connection,
    embedder: Embedder,
    collection_id: UUID,
    workspace_id: str,
    body: ChatIn,
    settings: Settings,
    user_id: UUID,
) -> Iterator[str]:
    """Prepare one chat turn (conversation, history, retrieval, model) and return its events."""
    conversation_id, history, summary = _open_turn(
        conn, body, collection_id, workspace_id, settings, user_id
    )
    sources = retrieve_for_question(conn, embedder, collection_id, body.query, settings)
    return turn_events(
        llm=build_llm(settings) if sources else None,
        instruction=_turn_instruction(conn, collection_id),
        settings=settings,
        conversation_id=conversation_id,
        question=body.query,
        contents=build_contents(body.query, history, sources, summary),
        sources=sources,
    )


def table_chat_events(
    conn: psycopg.Connection,
    collection_id: UUID,
    workspace_id: str,
    body: ChatIn,
    settings: Settings,
    user_id: UUID,
    answer_text: str,
) -> Iterator[str]:
    """Stream a table answer as one chat turn and save it. It has no passage citations.

    The conversation is opened here, before the response starts, because the request's
    database connection closes once the route returns.
    """
    conversation_id, _, _ = _open_turn(conn, body, collection_id, workspace_id, settings, user_id)
    return _table_turn_events(settings, conversation_id, body.query, answer_text)


def _table_turn_events(
    settings: Settings, conversation_id: UUID, question: str, answer_text: str
) -> Iterator[str]:
    """Send the table answer as one delta, then save the turn."""
    yield sse_frame("conversation", {"conversation_id": str(conversation_id)})
    yield sse_frame("delta", {"text": answer_text})
    yield from _finish_turn(settings, conversation_id, question, answer_text, [])


def _turn_instruction(conn: psycopg.Connection, collection_id: UUID) -> str:
    """Return the streaming instruction with this collection's answer style added."""
    return with_style(STREAM_INSTRUCTION, collection_prompt_settings(conn, collection_id))
