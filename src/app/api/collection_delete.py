"""Remove a whole collection: every document, stray chunks, its table role, then its row.

Each document goes through `document_delete`, so every step is safe to repeat and a failure
part-way leaves a collection that can be deleted again. The row goes last. A collection with a
document that is queued or being indexed is refused (409), because the worker would write its
chunks back.
"""

from uuid import UUID

from fastapi import HTTPException

from app.api import document_delete
from app.config.settings import Settings
from app.db import document_removal
from app.db.collections import expired_collection_ids, list_documents
from app.db.database import AsyncDb, connect_async_db
from app.observability.logs import get_logger
from app.rag.storage.chunk_store import close_async_chunk_stores, get_async_chunk_store
from app.rag.storage.document_storage import ObjectStorage, build_storage

logger = get_logger(__name__)


async def delete_collection(
    db: AsyncDb, storage: ObjectStorage, settings: Settings, collection_id: UUID
) -> None:
    """Delete the collection everywhere. 409 when any of its documents is being indexed."""
    documents = await list_documents(db, collection_id)
    if any(item.status in document_delete.BUSY_STATUSES for item in documents):
        raise HTTPException(
            status_code=409,
            detail="A document is being indexed. Delete the collection once indexing finishes.",
        )
    for item in documents:
        await document_delete.delete_document(
            db, storage, settings, collection_id, item.document_id
        )
    stray = await get_async_chunk_store(settings).delete_collection(str(collection_id))
    role_dropped = await document_removal.drop_collection_role(db, collection_id)
    await document_removal.delete_collection_row(db, collection_id)
    logger.info(
        "collection_deleted", collection_id=str(collection_id), documents=len(documents),
        stray_chunks=stray, role_dropped=role_dropped,
    )


async def purge_expired(settings: Settings) -> int:
    """Delete every collection past `collection_retention_days`; return how many were deleted.

    0 days keeps collections forever. A collection that is still indexing, or whose delete
    fails, is skipped and tried again on the next run; one failure never stops the others.
    """
    if settings.collection_retention_days == 0:
        return 0
    deleted = 0
    try:
        async with connect_async_db(settings.database_url) as db:
            storage = build_storage(settings)
            for collection_id in await expired_collection_ids(
                db, settings.collection_retention_days
            ):
                try:
                    await delete_collection(db, storage, settings, collection_id)
                    deleted += 1
                except Exception as error:
                    logger.warning(
                        "collection_expiry_skipped", collection_id=str(collection_id),
                        error_type=type(error).__name__,
                    )
    finally:
        await close_async_chunk_stores()
    logger.info("collections_expired", deleted=deleted, days=settings.collection_retention_days)
    return deleted
