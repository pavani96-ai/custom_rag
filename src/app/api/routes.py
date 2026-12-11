"""HTTP route handlers for collections, uploads, search, answers, and chat.

Handlers check the request, then call the pipelines in this package. Business steps live in
answer_pipeline.py and upload_pipeline.py, and data access lives in app/db/.
"""

import mimetypes
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from app.api import (
    answer_pipeline,
    auth,
    collection_delete,
    document_delete,
    embedding_change,
    question_router,
    rate_limit,
    upload_pipeline,
)
from app.config.settings import Settings, get_settings
from app.db import collections as collection_db
from app.db import conversations
from app.db.collections import insert_collection, list_collections, list_documents
from app.db.connection import get_db
from app.db.database import AsyncDb
from app.db.jobs import job_status
from app.exception_handling.exceptions import StorageError
from app.guardrails.rails import answer_refused
from app.guardrails.refusals import ANSWER_REFUSAL, answer_outcome
from app.observability import get_logger, log_context_value, tracing
from app.observability.metrics import record_answer_outcome
from app.rag.providers.embedder import Embedder, get_embedder
from app.rag.routing.classifier import small_talk_reply
from app.rag.routing.rewriter import rewrite_question
from app.rag.services.hybrid_pipeline import search_reranked
from app.rag.storage.document_storage import ObjectStorage, get_storage
from app.schema import models
from app.utils.chat_stream import text_stream

logger = get_logger(__name__)

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}


@router.get("/me", response_model=models.MeOut)
async def me(user_id: UUID = Depends(auth.current_user_id)) -> dict[str, UUID]:
    """Return the caller's user ID: the token is verified, so the agents can trust it."""
    return {"user_id": user_id}


@router.post(
    "/workspaces/{workspace_id}/collections", status_code=201, response_model=models.CollectionOut
)
async def create_collection(
    workspace_id: UUID, body: models.CollectionIn, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> dict:
    """Create a collection in the workspace. Owners and editors only."""
    await auth.authorize_workspace_write(db, workspace_id, user_id)
    return await insert_collection(db, workspace_id, body)


@router.get("/workspaces/{workspace_id}/collections", response_model=list[models.CollectionOut])
async def list_workspace_collections(
    workspace_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[dict]:
    """List the workspace's collections, newest first. Any workspace member may read."""
    await auth.authorize_workspace_read(db, workspace_id, user_id)
    return await list_collections(db, workspace_id)


def _found(collection: dict | None) -> dict:
    """Return the collection row, or raise 404 when it vanished after the access check."""
    if collection is None:
        raise HTTPException(status_code=404, detail="Unknown collection.")
    return collection


@router.get("/collections/{collection_id}", response_model=models.CollectionOut)
async def get_one_collection(
    collection_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> dict:
    """Return one collection, so QueryMesh can check its research flag."""
    await auth.authorize_collection(db, collection_id, user_id)
    return _found(await collection_db.get_collection(db, collection_id))


@router.delete("/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_collection(
    collection_id: UUID, db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> Response:
    """Delete a collection with all its documents, text, tables, and conversations."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    await collection_delete.delete_collection(db, storage, settings, collection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/collections/{collection_id}/embedding-profile", response_model=models.EmbeddingProfileOut
)
async def get_embedding_profile(
    collection_id: UUID, db: AsyncDb = Depends(get_db), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> models.EmbeddingProfileOut:
    """Return the collection's embedding model and the progress of a change to another."""
    await auth.authorize_collection(db, collection_id, user_id)
    return await embedding_change.embedding_state(db, settings, collection_id)


@router.post(
    "/collections/{collection_id}/embedding-profile", status_code=status.HTTP_202_ACCEPTED,
    response_model=models.EmbeddingProfileOut,
)
async def change_embedding_profile(
    collection_id: UUID, body: models.EmbeddingProfileIn, db: AsyncDb = Depends(get_db),
    settings: Settings = Depends(get_settings), user_id: UUID = Depends(auth.current_user_id),
) -> models.EmbeddingProfileOut:
    """Rebuild the collection's vectors with another embedding model in the background."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    return await embedding_change.change_embedding_profile(
        db, settings, collection_id, body.profile
    )


@router.put("/collections/{collection_id}/research", response_model=models.CollectionOut)
async def set_research(
    collection_id: UUID, body: models.CollectionResearchIn, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> dict:
    """Turn the collection's research flag on or off. Owners and editors only."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    return _found(await collection_db.set_collection_research(db, collection_id, body.research))


@router.post(
    "/collections/{collection_id}/uploads", response_model=list[models.UploadResult],
    dependencies=[Depends(rate_limit.limit_uploads)],
)
async def upload_files(
    collection_id: UUID, files: list[UploadFile], db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[models.UploadResult]:
    """Store each uploaded PDF and report the outcome per file. Nothing is indexed here."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    upload_pipeline.check_batch_size(files, settings)
    return [
        await upload_pipeline.process_upload(storage, collection_id, upload, settings)
        for upload in files
    ]


@router.post(
    "/collections/{collection_id}/uploads/link", response_model=models.UploadResult,
    dependencies=[Depends(rate_limit.limit_uploads)],
)
async def upload_link(
    collection_id: UUID, body: models.LinkUpload, db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> models.UploadResult:
    """Download a web link and store it like an upload. Nothing is indexed here."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    return await upload_pipeline.process_link(storage, collection_id, body.url, settings)


@router.post(
    "/collections/{collection_id}/documents/ingest", status_code=status.HTTP_202_ACCEPTED,
    response_model=list[models.IngestOut], dependencies=[Depends(rate_limit.limit_uploads)],
)
async def ingest_documents(
    collection_id: UUID, body: models.IngestIn, db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[models.IngestOut]:
    """Queue indexing for stored originals. Each file must already be in storage."""
    _check_batch_size(body, settings)
    workspace_id = await auth.authorize_collection(db, collection_id, user_id, write=True)
    await embedding_change.refuse_while_migrating(db, collection_id)
    return [
        await upload_pipeline.queue_one(db, storage, collection_id, workspace_id, item)
        for item in body.documents
    ]


@router.post(
    "/collections/{collection_id}/documents/{document_id}/retry",
    status_code=status.HTTP_202_ACCEPTED, response_model=models.IngestOut,
    dependencies=[Depends(rate_limit.limit_uploads)],
)
async def retry_document(
    collection_id: UUID, document_id: UUID, db: AsyncDb = Depends(get_db),
    settings: Settings = Depends(get_settings), user_id: UUID = Depends(auth.current_user_id),
) -> models.IngestOut:
    """Queue a failed document, or one with no searchable text, for indexing again."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    await embedding_change.refuse_while_migrating(db, collection_id)
    return await upload_pipeline.retry_one(db, settings, collection_id, document_id)


@router.post(
    "/collections/{collection_id}/documents/{document_id}/reingest",
    status_code=status.HTTP_202_ACCEPTED, response_model=models.IngestOut,
    dependencies=[Depends(rate_limit.limit_uploads)],
)
async def reingest_document(
    collection_id: UUID, document_id: UUID, db: AsyncDb = Depends(get_db),
    settings: Settings = Depends(get_settings), user_id: UUID = Depends(auth.current_user_id),
) -> models.IngestOut:
    """Index a stored document again from its original, replacing its chunks and tables."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    await embedding_change.refuse_while_migrating(db, collection_id)
    return await upload_pipeline.retry_one(db, settings, collection_id, document_id, reingest=True)


@router.delete(
    "/collections/{collection_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def remove_document(
    collection_id: UUID, document_id: UUID, db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> Response:
    """Delete a document: its chunks, graph links, tables, stored original, and database row."""
    await auth.authorize_collection(db, collection_id, user_id, write=True)
    await document_delete.delete_document(db, storage, settings, collection_id, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/collections/{collection_id}/documents", response_model=list[models.DocumentOut])
async def get_documents(
    collection_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[models.DocumentOut]:
    """List the collection's documents with their indexing status, for the documents panel."""
    await auth.authorize_collection(db, collection_id, user_id)
    return await list_documents(db, collection_id)


def _check_batch_size(body: models.IngestIn, settings: Settings) -> None:
    """Reject an ingest request that lists more originals than the configured batch limit."""
    if len(body.documents) > settings.max_batch_files:
        raise HTTPException(
            status_code=422,
            detail=f"At most {settings.max_batch_files} files per ingest request.",
        )


@router.post(
    "/collections/{collection_id}/search", response_model=list[models.Passage],
    dependencies=[Depends(rate_limit.limit_questions)],
)
async def search_collection(
    collection_id: UUID, body: models.SearchIn, db: AsyncDb = Depends(get_db),
    embedder: Embedder = Depends(get_embedder), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[models.Passage]:
    """Rank passages from ready documents: semantic and keyword search, then reranking."""
    await auth.authorize_collection(db, collection_id, user_id)
    body = answer_pipeline.mask_request(body, settings)
    trace = _trace("search-passages", body.query, collection_id, user_id, None)
    with _ended_on_error(trace), trace.active():
        passages = await search_reranked(db, collection_id, body, embedder, settings)
    trace.end(
        [{"filename": item.filename, "page": item.page, "score": item.score} for item in passages]
    )
    return passages


@router.post(
    "/collections/{collection_id}/ask", response_model=models.Answer,
    response_model_exclude_none=True, dependencies=[Depends(rate_limit.limit_questions)],
)
async def ask_collection(
    collection_id: UUID, body: models.AskIn, db: AsyncDb = Depends(get_db),
    embedder: Embedder = Depends(get_embedder), include_contexts: bool = False,
    include_sql: bool = False, settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> models.Answer:
    """Answer one question and identify the retrieved passages that support it.

    A follow-up is first rewritten to stand on its own from its history (a first question goes
    as it is); the answer then reports the rewritten question in standalone_question when it
    changed. With include_sql, the answer also
    lists the table queries that ran and their rows (for evals).
    """
    await auth.authorize_collection(db, collection_id, user_id)
    body = answer_pipeline.mask_request(body, settings)
    trace = _trace("answer-question", body.query, collection_id, user_id, body.conversation_id)
    reply = small_talk_reply(body.query)
    if reply is not None:
        return _small_talk_answer(trace, reply)
    with _ended_on_error(trace), trace.active():
        history, summary = await answer_pipeline.ask_history(
            db, settings, body, collection_id, user_id
        )
        catalog = await question_router.collection_catalog(db, collection_id, settings)
        question = await rewrite_question(settings, body.query, history, summary, catalog)
        asked = models.SearchIn(query=question, top_k=body.top_k)
        with tracing.capture_sql() as queries:
            answer = await question_router.answer_routed(
                db, embedder, collection_id, asked, include_contexts, settings
            )
        answer = await _checked_answer(settings, body.query, answer)
    _record_outcome(trace, answer.route or "hybrid", answer_outcome(answer.answer))
    trace.end(
        answer.answer,
        metadata={
            "route": answer.route, "standalone_question": question,
            "guardrails": settings.guardrails_enabled, "blocked": answer.route == "blocked",
            "answer_top_k": settings.answer_top_k,
        },
    )
    if include_sql:
        answer = answer.model_copy(update={"executed_sql": queries})
    if question == body.query:
        return answer
    return answer.model_copy(update={"standalone_question": question})


def _small_talk_answer(trace: tracing.RequestTrace, reply: str) -> models.Answer:
    """Answer a greeting, thanks, or goodbye politely: no rail, rewrite, router, or search."""
    logger.info("question_small_talk")
    _record_outcome(trace, "small_talk", answer_outcome(reply))
    trace.end(reply, metadata={"route": "small_talk"})
    return models.Answer(answer=reply, sources=[], route="small_talk")


async def _checked_answer(
    settings: Settings, question: str, answer: models.Answer
) -> models.Answer:
    """Replace an answer that leaks internal names or fails the output rail with a refusal."""
    if await answer_refused(settings, question, answer.answer, answer.route):
        return models.Answer(answer=ANSWER_REFUSAL, sources=[], route=answer.route)
    return answer


@router.post(
    "/collections/{collection_id}/chat/stream",
    dependencies=[Depends(rate_limit.limit_questions)],
)
async def chat_stream(
    collection_id: UUID, body: models.ChatIn, db: AsyncDb = Depends(get_db),
    embedder: Embedder = Depends(get_embedder), settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(auth.current_user_id),
) -> StreamingResponse:
    """Answer a question in a conversation, streaming text deltas as server-sent events.

    A follow-up is rewritten to stand on its own before routing and search (a first question
    goes as it is); the turn is saved as sent to the models, with personal data masked.
    """
    clock = tracing.StageClock()
    workspace_id = await auth.authorize_collection(db, collection_id, user_id)
    body = answer_pipeline.mask_request(body, settings)
    trace = _trace("chat-turn", body.query, collection_id, user_id, body.conversation_id)
    with _ended_on_error(trace), trace.active():
        turn = await answer_pipeline.open_chat_turn(
            db, body, collection_id, workspace_id, settings, user_id
        )
    trace.set_session(str(turn.conversation_id))
    with _ended_on_error(trace), trace.active():
        question, search, routed = await _route_turn(
            db, embedder, collection_id, body, settings, turn
        )
    route = "hybrid" if routed is None else routed.route
    trace.annotate(
        {
            "route": route, "standalone_question": question,
            "guardrails": settings.guardrails_enabled, "blocked": route == "blocked",
            "answer_top_k": settings.answer_top_k,
        }
    )
    events = await _turn_events(
        db, embedder, collection_id, workspace_id, body, settings, user_id, turn, search, routed,
        clock,
    )
    return StreamingResponse(
        trace.stream(_counted(events, route, trace)), media_type="text/event-stream",
        headers={"cache-control": "no-cache"},
    )


async def _counted(
    frames: AsyncIterator[str], route: str, trace: tracing.RequestTrace
) -> AsyncIterator[str]:
    """Pass a chat turn's frames through, recording its outcome from the done or error frame."""
    async for frame in frames:
        event, data = _final_frame(frame)
        if event == "done":
            _record_outcome(trace, route, answer_outcome(str(data.get("answer", ""))))
        elif event == "error":
            _record_outcome(trace, route, "error")
        yield frame


def _final_frame(frame: str) -> tuple[str, dict]:
    """Return the event and data of a done or error frame; ("", {}) for any other frame."""
    if not frame.startswith(("event: done", "event: error")):
        return "", {}
    return tracing.parse_frame(frame)


def _record_outcome(trace: tracing.RequestTrace, route: str, outcome: str) -> None:
    """Count how the answer ended and score the trace with its route and outcome."""
    record_answer_outcome(route, outcome)
    trace.score("route", route)
    trace.score("outcome", outcome)


async def _route_turn(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, body: models.ChatIn, settings: Settings,
    turn: answer_pipeline.ChatTurn,
) -> tuple[str, models.SearchIn, question_router.RoutedChat | None]:
    """Rewrite and route the turn: (question, search, routed).

    Prompt injection is caught by the router's injection choice (route `blocked`), in the same
    call. A message that is only small talk gets its polite fixed reply with no model call. A
    None routed answer means the document chat path answers.
    """
    reply = small_talk_reply(body.query)
    if reply is not None:
        logger.info("question_small_talk")
        return body.query, models.SearchIn(
            query=body.query
        ), question_router.RoutedChat("small_talk", text_stream(reply))
    catalog = await question_router.collection_catalog(db, collection_id, settings)
    question = await rewrite_question(settings, body.query, turn.history, turn.summary, catalog)
    search = models.SearchIn(query=question)
    routed = await question_router.routed_chat_answer(
        db, embedder, collection_id, question, settings, search
    )
    return question, search, routed


async def _turn_events(
    db: AsyncDb, embedder: Embedder, collection_id: UUID, workspace_id: str, body: models.ChatIn,
    settings: Settings, user_id: UUID, turn: answer_pipeline.ChatTurn, search: models.SearchIn,
    routed: question_router.RoutedChat | None, clock: tracing.StageClock,
) -> AsyncIterator[str]:
    """Return the server-sent events of the routed answer, or of document chat."""
    if routed is not None:
        return await answer_pipeline.routed_chat_events(
            db, collection_id, workspace_id, body, settings, user_id, routed.deltas, turn=turn,
            route=routed.route, clock=clock,
        )
    return await answer_pipeline.chat_events(
        db, embedder, collection_id, workspace_id, body, settings, user_id, turn=turn,
        search_query=search.query, multihop=search.multihop, clock=clock, search=search,
    )


def _trace(
    name: str, question: str, collection_id: UUID, user_id: UUID, conversation_id: UUID | None
) -> tracing.RequestTrace:
    """Open the request's Langfuse trace: the user's own words, user, and conversation."""
    return tracing.start_request_trace(
        name, question, user_id=str(user_id),
        session_id=None if conversation_id is None else str(conversation_id),
        metadata={"collection_id": str(collection_id), "request_id": _request_id()},
    )


def _request_id() -> str:
    """Return the request's ID (the x-request-id header or a new one), to find its trace."""
    return log_context_value("request_id")


@contextmanager
def _ended_on_error(trace: tracing.RequestTrace) -> Iterator[None]:
    """End the trace with the error's type when the block raises, then re-raise."""
    try:
        yield
    except Exception as error:
        trace.end(error=type(error).__name__)
        raise


@router.get(
    "/collections/{collection_id}/conversations", response_model=list[models.ConversationOut]
)
async def list_collection_conversations(
    collection_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> list[dict]:
    """List the signed-in user's conversations in the collection, newest first."""
    await auth.authorize_collection(db, collection_id, user_id)
    return await conversations.list_conversations(db, collection_id, user_id)


@router.get(
    "/collections/{collection_id}/conversations/{conversation_id}",
    response_model=models.ConversationDetail,
)
async def get_collection_conversation(
    collection_id: UUID, conversation_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> dict:
    """Return one conversation with its messages and their citations."""
    await auth.authorize_collection(db, collection_id, user_id)
    title = await conversations.conversation_title(db, conversation_id, collection_id, user_id)
    if title is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    messages = [
        models.MessageOut.model_validate(message)
        for message in await conversations.conversation_messages(db, conversation_id)
    ]
    return {"id": conversation_id, "title": title, "messages": messages}


@router.delete(
    "/collections/{collection_id}/conversations/{conversation_id}",
    status_code=204,
)
async def delete_collection_conversation(
    collection_id: UUID, conversation_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> Response:
    """Delete one of the user's conversations with its messages. Unknown IDs return 404."""
    await auth.authorize_collection(db, collection_id, user_id)
    if not await conversations.delete_conversation(db, conversation_id, collection_id, user_id):
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    return Response(status_code=204)


def original_response(key: str, data: bytes) -> Response:
    """Build the response for a stored original. Only PDFs open inline; other types download."""
    media_type = mimetypes.guess_type(key)[0] or "application/octet-stream"
    disposition = "inline" if key.endswith(".pdf") else "attachment"
    return Response(
        content=data, media_type=media_type,
        headers={"content-disposition": disposition, "x-content-type-options": "nosniff"},
    )


@router.get("/collections/{collection_id}/documents/{document_id}/original")
async def document_original(
    collection_id: UUID, document_id: UUID, db: AsyncDb = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage), user_id: UUID = Depends(auth.current_user_id),
) -> Response:
    """Return the stored original so the source viewer can open it."""
    await auth.authorize_collection(db, collection_id, user_id)
    key = await conversations.document_storage_key(db, collection_id, document_id)
    if key is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    try:
        data = await storage.aload(key)
    except StorageError as exc:
        raise HTTPException(status_code=404, detail="Original file is not available.") from exc
    return original_response(key, data)


@router.get("/collections/{collection_id}/jobs/{job_id}", response_model=models.JobOut)
async def get_job(
    collection_id: UUID, job_id: UUID, db: AsyncDb = Depends(get_db),
    user_id: UUID = Depends(auth.current_user_id),
) -> dict:
    """Return the status of one ingest job in the collection, for the upload page to poll."""
    await auth.authorize_collection(db, collection_id, user_id)
    status_row = await job_status(db, collection_id, job_id)
    if status_row is None:
        raise HTTPException(status_code=404, detail="Unknown job.")
    return status_row
