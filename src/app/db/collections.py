"""Collection and document lookups scoped to one collection."""

from uuid import UUID

from psycopg.types.json import Jsonb

from app.db.database import AsyncDb
from app.schema.models import CollectionIn, DocumentOut, DocumentSummary


async def insert_collection(db: AsyncDb, workspace_id: UUID, body: CollectionIn) -> dict:
    """Insert a collection row and return its id, workspace, title, and research flag."""
    return await db.query_one(
        """
        INSERT INTO collections
            (id, workspace_id, title, description, instructions, response_preferences, research)
        VALUES (gen_random_uuid(), %s, %s, %s, %s, %s, %s)
        RETURNING id, workspace_id, title, research
        """,
        (
            workspace_id, body.title, body.description, body.instructions,
            Jsonb(body.response_preferences.model_dump()), body.research,
        ),
    )


async def list_collections(db: AsyncDb, workspace_id: UUID) -> list[dict]:
    """Return the workspace's collections, newest first, as id, workspace, title, and research."""
    return await db.query(
        """
        SELECT id, workspace_id, title, research
        FROM collections
        WHERE workspace_id = %s
        ORDER BY created_at DESC
        """,
        (workspace_id,),
    )


async def expired_collection_ids(db: AsyncDb, retention_days: int) -> list[UUID]:
    """Return the IDs of collections created more than `retention_days` days ago, oldest first."""
    rows = await db.query(
        """
        SELECT id FROM collections
        WHERE created_at < now() - make_interval(days => %s)
        ORDER BY created_at
        """,
        (retention_days,),
    )
    return [row["id"] for row in rows]


async def get_collection(db: AsyncDb, collection_id: UUID) -> dict | None:
    """Return one collection's id, workspace, title, and research flag, or None."""
    return await db.query_one(
        "SELECT id, workspace_id, title, research FROM collections WHERE id = %s",
        (collection_id,),
    )


async def set_collection_research(db: AsyncDb, collection_id: UUID, research: bool) -> dict | None:
    """Set the collection's research flag and return the collection, or None when unknown."""
    return await db.query_one(
        """
        UPDATE collections SET research = %s, updated_at = now() WHERE id = %s
        RETURNING id, workspace_id, title, research
        """,
        (research, collection_id),
    )


async def collection_membership(
    db: AsyncDb, collection_id: UUID, user_id: UUID
) -> tuple[str, str] | None:
    """Return (workspace_id, role) when the user is a member of the collection's workspace."""
    row = await db.query_one(
        """
        SELECT c.workspace_id, wm.role
        FROM collections c
        JOIN workspace_members wm ON wm.workspace_id = c.workspace_id
        WHERE c.id = %s AND wm.user_id = %s
        """,
        (collection_id, user_id),
    )
    if row is None:
        return None
    return str(row["workspace_id"]), str(row["role"])


async def workspace_role(db: AsyncDb, workspace_id: UUID, user_id: UUID) -> str | None:
    """Return the user's role in the workspace, or None when they are not a member."""
    role = await db.query_value(
        "SELECT role FROM workspace_members WHERE workspace_id = %s AND user_id = %s",
        (workspace_id, user_id),
    )
    return None if role is None else str(role)


async def ready_documents(db: AsyncDb, collection_id: UUID) -> list[DocumentSummary]:
    """Return the ready documents ordered by filename, so the router's numbers are stable."""
    rows = await db.query(
        "SELECT id, filename, title FROM documents WHERE collection_id = %s AND status = 'ready' "
        "ORDER BY filename, id",
        (collection_id,),
    )
    return [
        DocumentSummary(
            document_id=str(row["id"]), filename=row["filename"], title=row["title"] or "",
        )
        for row in rows
    ]


async def list_documents(db: AsyncDb, collection_id: UUID) -> list[DocumentOut]:
    """Return every document of the collection with its status, newest change first."""
    rows = await db.query(
        "SELECT id AS document_id, filename, status, error_message, updated_at FROM documents "
        "WHERE collection_id = %s ORDER BY updated_at DESC, id",
        (collection_id,),
    )
    return [DocumentOut(**row) for row in rows]


async def ready_document_ids(db: AsyncDb, collection_id: UUID) -> list[str]:
    """Return the IDs of the collection's documents that are ready to search."""
    rows = await db.query(
        "SELECT id FROM documents WHERE collection_id = %s AND status = 'ready'",
        (collection_id,),
    )
    return [str(row["id"]) for row in rows]
