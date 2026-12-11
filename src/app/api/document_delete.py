"""Remove one document from a collection: index, tables, stored original, then its row.

The row goes last, so a failure part-way leaves a document that can be deleted again; every
step is safe to repeat. A document that is queued or being indexed is refused (409), because the
worker would write its chunks back.
"""

from uuid import UUID

from fastapi import HTTPException

from app.config.settings import Settings
from app.db import document_removal
from app.db.database import AsyncDb
from app.db.jobs import find_retry_candidate
from app.exception_handling.exceptions import StorageError
from app.observability.logs import get_logger
from app.rag.storage.chunk_store import get_async_chunk_store
from app.rag.storage.document_storage import ObjectStorage

logger = get_logger(__name__)

BUSY_STATUSES = ("queued", "processing")


async def delete_document(
    db: AsyncDb, storage: ObjectStorage, settings: Settings, collection_id: UUID,
    document_id: UUID,
) -> None:
    """Delete the document everywhere. 404 when it is not in the collection, 409 when busy."""
    candidate = await find_retry_candidate(db, collection_id, document_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    if candidate.status in BUSY_STATUSES:
        raise HTTPException(
            status_code=409, detail="This document is being indexed. Delete it once it finishes."
        )
    chunks = await get_async_chunk_store(settings).delete_document(str(document_id))
    tables = await document_removal.drop_document_tables(db, document_id)
    await _delete_original(db, storage, document_id, candidate.storage_key)
    await document_removal.delete_document_row(db, collection_id, document_id)
    logger.info(
        "document_deleted", collection_id=str(collection_id), document_id=str(document_id),
        chunks=chunks, tables=tables,
    )


async def _delete_original(
    db: AsyncDb, storage: ObjectStorage, document_id: UUID, storage_key: str
) -> None:
    """Remove the stored original unless another document row still uses it."""
    if await document_removal.other_documents_with_original(db, document_id, storage_key):
        return
    try:
        await storage.adelete(storage_key)
    except (StorageError, NotImplementedError) as error:
        logger.warning("original_delete_failed", error_type=type(error).__name__)
