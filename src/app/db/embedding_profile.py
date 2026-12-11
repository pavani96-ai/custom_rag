"""A collection's embedding profile and the state of a move to another one (owner, 2026-12-11).

collections.embedding_profile names the profile searches use; migration_target, migration_status
and the two counters describe a rebuild in progress. The API reads and starts it (async); the
worker moves it along (sync).
"""

from uuid import UUID

from app.config.settings import get_settings
from app.db.database import AsyncDb, Db
from app.rag.providers.profiles import DEFAULT_PROFILE

RUNNING = "running"
FAILED = "failed"

# A running rebuild is alive while its stamp is newer than this many seconds (the worker stamps it
# on every batch). Older means the worker died, and the rebuild counts as failed.
ALIVE = (
    "COALESCE(migration_status = 'running' AND "
    "migration_updated_at > now() - make_interval(secs => %s), false)"
)
STATUS = (
    "CASE WHEN migration_status = 'running' AND NOT COALESCE(migration_updated_at > "
    "now() - make_interval(secs => %s), false) THEN 'failed' ELSE migration_status END"
)


def _stale_s() -> int:
    """Return how many seconds without progress make a running rebuild count as failed."""
    return get_settings().embedding_migration_stale_s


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
        f"{STATUS} AS status, migration_done AS done, migration_total AS total "
        "FROM collections WHERE id = %s",
        (_stale_s(), collection_id),
    )
    return dict(row) if row else {}


async def start_migration(db: AsyncDb, collection_id: UUID, target: str) -> bool:
    """Mark a rebuild as running. False when a live one is already running (nothing changes).

    A rebuild that has not moved for EMBEDDING_MIGRATION_STALE_S can be started again.
    """
    changed = await db.execute(
        "UPDATE collections SET migration_target = %s, migration_status = %s, migration_done = 0, "
        "migration_total = 0, migration_updated_at = now() "
        f"WHERE id = %s AND NOT ({ALIVE})",
        (target, RUNNING, collection_id, _stale_s()),
    )
    return changed == 1


def set_total(db: Db, collection_id: str, total: int) -> None:
    """Record how many chunks the rebuild has to cover."""
    db.execute(
        "UPDATE collections SET migration_total = %s, migration_updated_at = now() WHERE id = %s",
        (total, collection_id),
    )


def add_progress(db: Db, collection_id: str, done: int) -> None:
    """Count chunks the rebuild has written, and stamp that it is still alive."""
    db.execute(
        "UPDATE collections SET migration_done = migration_done + %s, "
        "migration_updated_at = now() WHERE id = %s",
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
    """Return True while a live rebuild runs; new documents wait so no chunk misses the vector.

    A stalled rebuild does not hold documents back: starting it again picks up any chunk that
    still lacks the new vector.
    """
    status = await db.query_value(
        f"SELECT {STATUS} FROM collections WHERE id = %s", (_stale_s(), collection_id)
    )
    return status == RUNNING
