"""Collection and document lookups scoped to one collection."""

from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from app.schema.models import CollectionIn, DocumentOut, DocumentSummary


def insert_collection(conn: psycopg.Connection, workspace_id: UUID, body: CollectionIn) -> dict:
    """Insert a collection row and return its id, workspace, and title."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO collections
                (id, workspace_id, title, description, instructions, response_preferences)
            VALUES (gen_random_uuid(), %s, %s, %s, %s, %s)
            RETURNING id, workspace_id, title
            """,
            (
                workspace_id,
                body.title,
                body.description,
                body.instructions,
                Jsonb(body.response_preferences.model_dump()),
            ),
        )
        row = cur.fetchone()
    return {"id": row[0], "workspace_id": row[1], "title": row[2]}


def list_collections(conn: psycopg.Connection, workspace_id: UUID) -> list[dict]:
    """Return the workspace's collections, newest first, as id, workspace, and title."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, workspace_id, title
            FROM collections
            WHERE workspace_id = %s
            ORDER BY created_at DESC
            """,
            (workspace_id,),
        )
        rows = cur.fetchall()
    return [{"id": row[0], "workspace_id": row[1], "title": row[2]} for row in rows]


def collection_exists(conn: psycopg.Connection, collection_id: UUID) -> bool:
    """Return True when a collection with this id exists."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM collections WHERE id = %s", (collection_id,))
        return cur.fetchone() is not None


def collection_membership(
    conn: psycopg.Connection, collection_id: UUID, user_id: UUID
) -> tuple[str, str] | None:
    """Return (workspace_id, role) when the user is a member of the collection's workspace."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.workspace_id, wm.role
            FROM collections c
            JOIN workspace_members wm ON wm.workspace_id = c.workspace_id
            WHERE c.id = %s AND wm.user_id = %s
            """,
            (collection_id, user_id),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return str(row[0]), str(row[1])


def workspace_role(conn: psycopg.Connection, workspace_id: UUID, user_id: UUID) -> str | None:
    """Return the user's role in the workspace, or None when they are not a member."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT role FROM workspace_members WHERE workspace_id = %s AND user_id = %s",
            (workspace_id, user_id),
        )
        row = cur.fetchone()
    return str(row[0]) if row else None


def collection_workspace(conn: psycopg.Connection, collection_id: UUID) -> str:
    """Return the workspace that owns the collection."""
    with conn.cursor() as cur:
        cur.execute("SELECT workspace_id FROM collections WHERE id = %s", (collection_id,))
        row = cur.fetchone()
    return str(row[0])


def ready_documents(conn: psycopg.Connection, collection_id: UUID) -> list[DocumentSummary]:
    """Return the ready documents ordered by filename, so the router's numbers are stable."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, filename FROM documents WHERE collection_id = %s AND status = 'ready' "
            "ORDER BY filename, id",
            (collection_id,),
        )
        rows = cur.fetchall()
    return [DocumentSummary(document_id=str(row[0]), filename=row[1]) for row in rows]


def list_documents(conn: psycopg.Connection, collection_id: UUID) -> list[DocumentOut]:
    """Return every document of the collection with its status, newest change first."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, filename, status, error_message, updated_at FROM documents "
            "WHERE collection_id = %s ORDER BY updated_at DESC, id",
            (collection_id,),
        )
        rows = cur.fetchall()
    return [
        DocumentOut(
            document_id=row[0], filename=row[1], status=row[2], error_message=row[3],
            updated_at=row[4],
        )
        for row in rows
    ]


def ready_document_ids(conn: psycopg.Connection, collection_id: UUID) -> list[str]:
    """Return the IDs of the collection's documents that are ready to search."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM documents WHERE collection_id = %s AND status = 'ready'",
            (collection_id,),
        )
        return [str(row[0]) for row in cur.fetchall()]
