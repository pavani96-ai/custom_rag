"""A collection's embedding profile and the state of a move to another one (owner, 2026-12-11).

collections.embedding_profile names the profile searches use; migration_target, migration_status
and the two counters describe a rebuild in progress. The API reads and starts it (async); the
worker moves it along (sync).
"""

from uuid import UUID

from app.db.database import AsyncDb, Db
from app.rag.providers.profiles import DEFAULT_PROFILE

RUNNING = "running"
FAILED = "failed"


async def collection_profile_id(db: AsyncDb, collection_id: UUID) -> str:
    """Return the profile the collection is searched with ('default' for an unknown one)."""
    value = await db.query_value(
        "SELECT embedding_profile FROM collections WHERE id = %s", (collection_id,)
    )
    return str(value) if value else DEFAULT_PROFILE


def collection_profile_id_sync(db: Db, collection_id: str) -> str:
    """The same read for the worker, which indexes new chunks under the collection's profile."""
    value = db.query_value(
        "SELECT embedding_profile FROM collections WHERE id = %s", (collection_id,)
    )
    return str(value) if value else DEFAULT_PROFILE


async def migration_state(db: AsyncDb, collection_id: UUID) -> dict:
    """Return the collection's profile, migration target and status, and the progress counters."""
    row = await db.query_one(
        "SELECT embedding_profile AS profile, migration_target AS target, "
        "migration_status AS status, migration_done AS done, migration_total AS total "
        "FROM collections WHERE id = %s",
        (collection_id,),
    )
    return dict(row) if row else {}


async def start_migration(db: AsyncDb, collection_id: UUID, target: str) -> bool:
    """Mark a rebuild as running. False when one is already running (nothing changes)."""
    changed = await db.execute(
        "UPDATE collections SET migration_target = %s, migration_status = %s, migration_done = 0, "
        "migration_total = 0 WHERE id = %s AND migration_status IS DISTINCT FROM %s",
        (target, RUNNING, collection_id, RUNNING),
    )
    return changed == 1


def set_total(db: Db, collection_id: str, total: int) -> None:
    """Record how many chunks the rebuild has to cover."""
    db.execute("UPDATE collections SET migration_total = %s WHERE id = %s", (total, collection_id))


def add_progress(db: Db, collection_id: str, done: int) -> None:
    """Count chunks the rebuild has written."""
    db.execute(
        "UPDATE collections SET migration_done = migration_done + %s WHERE id = %s",
        (done, collection_id),
    )


def activate(db: Db, collection_id: str, target: str) -> None:
    """Switch searches to the new profile and clear the migration state, in one statement."""
    db.execute(
        "UPDATE collections SET embedding_profile = %s, migration_target = NULL, "
        "migration_status = NULL WHERE id = %s",
        (target, collection_id),
    )


def mark_failed(db: Db, collection_id: str) -> None:
    """Keep the old profile and show the rebuild as failed."""
    db.execute(
        "UPDATE collections SET migration_status = %s WHERE id = %s", (FAILED, collection_id)
    )


async def is_migrating(db: AsyncDb, collection_id: UUID) -> bool:
    """Return True while a rebuild runs; new documents wait so no chunk misses the new vector."""
    status = await db.query_value(
        "SELECT migration_status FROM collections WHERE id = %s", (collection_id,)
    )
    return status == RUNNING
