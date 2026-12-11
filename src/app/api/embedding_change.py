"""Start and report a collection's move to another embedding model (owner, 2026-12-11).

The rebuild runs in the worker (`rag/ingestion/embedding_migration.py`); the old profile keeps
answering until it finishes. While it runs, documents cannot be indexed (409), so no chunk is
left without the new vector.
"""

from uuid import UUID

from fastapi import HTTPException

from app.api import document_delete
from app.config.settings import Settings
from app.db import embedding_profile
from app.db.collections import list_documents
from app.db.database import AsyncDb
from app.observability.logs import get_logger
from app.rag.prompts import prompts
from app.rag.providers import profiles
from app.schema import models
from app.workers.tasks import migrate_embeddings_task

logger = get_logger(__name__)


async def embedding_state(
    db: AsyncDb, settings: Settings, collection_id: UUID
) -> models.EmbeddingProfileOut:
    """Return the collection's profile, the offered ones, and a rebuild's progress."""
    state = await embedding_profile.migration_state(db, collection_id)
    return models.EmbeddingProfileOut(
        profile=state.get("profile") or profiles.DEFAULT_PROFILE,
        options=[profiles.spec_of(settings.embedding_model, settings.embedding_dimension)]
        + [*settings.embedding_profile_options],
        target=state.get("target"), status=state.get("status"),
        done=state.get("done") or 0, total=state.get("total") or 0,
    )


async def change_embedding_profile(
    db: AsyncDb, settings: Settings, collection_id: UUID, wanted: str
) -> models.EmbeddingProfileOut:
    """Queue the rebuild. 422 for a profile not on offer, 409 when it is the current one, a
    document is being indexed, or another rebuild is running."""
    try:
        target = profiles.profile_for(settings, wanted)
    except ValueError:
        raise HTTPException(status_code=422, detail=prompts.EMBEDDING_PROFILE_UNKNOWN) from None
    current = await embedding_profile.collection_profile_id(db, collection_id)
    if target.profile_id == current:
        raise HTTPException(status_code=409, detail=prompts.EMBEDDING_PROFILE_SAME)
    documents = await list_documents(db, collection_id)
    busy = any(item.status in document_delete.BUSY_STATUSES for item in documents)
    if busy or not await embedding_profile.start_migration(db, collection_id, target.profile_id):
        raise HTTPException(status_code=409, detail=prompts.EMBEDDING_MIGRATION_BUSY)
    migrate_embeddings_task.delay(str(collection_id))
    logger.info("embedding_migration_queued", collection_id=str(collection_id))
    return await embedding_state(db, settings, collection_id)


async def refuse_while_migrating(db: AsyncDb, collection_id: UUID) -> None:
    """Raise 409 when the collection is changing its embedding model (documents wait)."""
    if await embedding_profile.is_migrating(db, collection_id):
        raise HTTPException(status_code=409, detail=prompts.EMBEDDING_MIGRATING)
