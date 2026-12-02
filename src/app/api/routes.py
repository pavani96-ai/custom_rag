"""HTTP route handlers for collections, uploads, search, answers, and chat.

Handlers check the request, then call the pipelines in this package. Business steps live in
answer_pipeline.py and upload_pipeline.py, and data access lives in app/db/.
"""

import mimetypes
from collections.abc import Iterator
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from app.api.answer_pipeline import (
    chat_events,
    search_passages,
    table_chat_events,
)
from app.api.auth import (
    authorize_collection,
    authorize_workspace_read,
    authorize_workspace_write,
    current_user_id,
)
from app.api.question_router import answer_routed, routed_table_answer
from app.api.upload_pipeline import (
    check_batch_size,
    process_upload,
    queue_one,
    retry_one,
)
from app.config.settings import Settings, get_settings
from app.db.collections import insert_collection, list_collections
from app.db.connection import get_db
from app.db.conversations import (
    conversation_messages,
    conversation_title,
    document_storage_key,
    list_conversations,
)
from app.db.jobs import job_status
from app.exception_handling.exceptions import StorageError
from app.rag.providers.embedder import Embedder, get_embedder
from app.rag.storage.document_storage import ObjectStorage, get_storage
from app.schema.models import (
    Answer,
    ChatIn,
    CollectionIn,
    CollectionOut,
    ConversationDetail,
    ConversationOut,
    IngestIn,
    IngestOut,
    JobOut,
    MessageOut,
    Passage,
    SearchIn,
    UploadResult,
)

router = APIRouter()


@router.post(
    "/workspaces/{workspace_id}/collections", status_code=201, response_model=CollectionOut
)
def create_collection(
    workspace_id: UUID,
    body: CollectionIn,
    conn: psycopg.Connection = Depends(get_db),
    user_id: UUID = Depends(current_user_id),
) -> dict:
    """Create a collection in the workspace. Owners and editors only."""
    authorize_workspace_write(conn, workspace_id, user_id)
    return insert_collection(conn, workspace_id, body)


@router.get("/workspaces/{workspace_id}/collections", response_model=list[CollectionOut])
def list_workspace_collections(
    workspace_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    user_id: UUID = Depends(current_user_id),
) -> list[dict]:
    """List the workspace's collections, newest first. Any workspace member may read."""
    authorize_workspace_read(conn, workspace_id, user_id)
    return list_collections(conn, workspace_id)


@router.post("/collections/{collection_id}/uploads", response_model=list[UploadResult])
async def upload_files(
    collection_id: UUID,
    files: list[UploadFile],
    conn: psycopg.Connection = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> list[UploadResult]:
    """Store each uploaded PDF and report the outcome per file. Nothing is indexed here."""
    authorize_collection(conn, collection_id, user_id, write=True)
    check_batch_size(files, settings)
    return [await process_upload(storage, collection_id, upload, settings) for upload in files]


@router.post(
    "/collections/{collection_id}/documents/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=list[IngestOut],
)
def ingest_documents(
    collection_id: UUID,
    body: IngestIn,
    conn: psycopg.Connection = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> list[IngestOut]:
    """Queue indexing for stored originals. Each file must already be in storage."""
    _check_batch_size(body, settings)
    workspace_id = authorize_collection(conn, collection_id, user_id, write=True)
    return [queue_one(conn, storage, collection_id, workspace_id, item) for item in body.documents]


@router.post(
    "/collections/{collection_id}/documents/{document_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestOut,
)
def retry_document(
    collection_id: UUID,
    document_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> IngestOut:
    """Queue a failed document, or one with no searchable text, for indexing again."""
    authorize_collection(conn, collection_id, user_id, write=True)
    return retry_one(conn, settings, collection_id, document_id)


def _check_batch_size(body: IngestIn, settings: Settings) -> None:
    """Reject an ingest request that lists more originals than the configured batch limit."""
    if len(body.documents) > settings.max_batch_files:
        raise HTTPException(
            status_code=422,
            detail=f"At most {settings.max_batch_files} files per ingest request.",
        )


@router.post("/collections/{collection_id}/search", response_model=list[Passage])
def search_collection(
    collection_id: UUID,
    body: SearchIn,
    conn: psycopg.Connection = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> list[Passage]:
    """Rank passages from ready documents in the collection using semantic and keyword search."""
    authorize_collection(conn, collection_id, user_id)
    return search_passages(conn, collection_id, body, embedder, settings)


@router.post(
    "/collections/{collection_id}/ask", response_model=Answer, response_model_exclude_none=True
)
def ask_collection(
    collection_id: UUID,
    body: SearchIn,
    conn: psycopg.Connection = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    include_contexts: bool = False,
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> Answer:
    """Answer one question and identify the retrieved passages that support it."""
    authorize_collection(conn, collection_id, user_id)
    return answer_routed(conn, embedder, collection_id, body, include_contexts, settings)


@router.post("/collections/{collection_id}/chat/stream")
def chat_stream(
    collection_id: UUID,
    body: ChatIn,
    conn: psycopg.Connection = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
    user_id: UUID = Depends(current_user_id),
) -> StreamingResponse:
    """Answer a question in a conversation, streaming text deltas as server-sent events."""
    workspace_id = authorize_collection(conn, collection_id, user_id)
    table_text = routed_table_answer(conn, settings, collection_id, body.query)
    events: Iterator[str]
    if table_text is not None:
        events = table_chat_events(
            conn, collection_id, workspace_id, body, settings, user_id, table_text
        )
    else:
        events = chat_events(conn, embedder, collection_id, workspace_id, body, settings, user_id)
    return StreamingResponse(
        events, media_type="text/event-stream", headers={"cache-control": "no-cache"}
    )


@router.get("/collections/{collection_id}/conversations", response_model=list[ConversationOut])
def list_collection_conversations(
    collection_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    user_id: UUID = Depends(current_user_id),
) -> list[dict]:
    """List the signed-in user's conversations in the collection, newest first."""
    authorize_collection(conn, collection_id, user_id)
    return list_conversations(conn, collection_id, user_id)


@router.get(
    "/collections/{collection_id}/conversations/{conversation_id}",
    response_model=ConversationDetail,
)
def get_collection_conversation(
    collection_id: UUID,
    conversation_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    user_id: UUID = Depends(current_user_id),
) -> dict:
    """Return one conversation with its messages and their citations."""
    authorize_collection(conn, collection_id, user_id)
    title = conversation_title(conn, conversation_id, collection_id, user_id)
    if title is None:
        raise HTTPException(status_code=404, detail="Unknown conversation.")
    messages = [
        MessageOut.model_validate(message)
        for message in conversation_messages(conn, conversation_id)
    ]
    return {"id": conversation_id, "title": title, "messages": messages}


def original_response(key: str, data: bytes) -> Response:
    """Build the response for a stored original. Only PDFs open inline; other types download."""
    media_type = mimetypes.guess_type(key)[0] or "application/octet-stream"
    disposition = "inline" if key.endswith(".pdf") else "attachment"
    return Response(
        content=data,
        media_type=media_type,
        headers={"content-disposition": disposition, "x-content-type-options": "nosniff"},
    )


@router.get("/collections/{collection_id}/documents/{document_id}/original")
def document_original(
    collection_id: UUID,
    document_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
    user_id: UUID = Depends(current_user_id),
) -> Response:
    """Return the stored original so the source viewer can open it."""
    authorize_collection(conn, collection_id, user_id)
    key = document_storage_key(conn, collection_id, document_id)
    if key is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    try:
        data = storage.load(key)
    except StorageError as exc:
        raise HTTPException(status_code=404, detail="Original file is not available.") from exc
    return original_response(key, data)


@router.get("/collections/{collection_id}/jobs/{job_id}", response_model=JobOut)
def get_job(
    collection_id: UUID,
    job_id: UUID,
    conn: psycopg.Connection = Depends(get_db),
    user_id: UUID = Depends(current_user_id),
) -> dict:
    """Return the status of one ingest job in the collection, for the upload page to poll."""
    authorize_collection(conn, collection_id, user_id)
    status_row = job_status(conn, collection_id, job_id)
    if status_row is None:
        raise HTTPException(status_code=404, detail="Unknown job.")
    return status_row
