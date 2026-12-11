"""Database steps for removing one document: its tables, its row, and who shares its original."""

from uuid import UUID

from psycopg import sql

from app.db.database import AsyncDb
from app.db.dataset_access import collection_role

DOCUMENT_TABLES = """
SELECT c.table_name FROM dataset_child_tables c
JOIN dataset_tables d ON d.id = c.dataset_id
WHERE d.document_id = %s
UNION ALL
SELECT table_name FROM dataset_tables WHERE document_id = %s
"""


async def drop_document_tables(db: AsyncDb, document_id: UUID) -> int:
    """Drop the document's `ds` tables (a table file only) and forget their metadata.

    Return how many tables were dropped. Safe to repeat.
    """
    rows = await db.query(DOCUMENT_TABLES, (document_id, document_id))
    for row in rows:
        await db.execute(
            sql.SQL("DROP TABLE IF EXISTS ds.{}").format(sql.Identifier(row["table_name"]))
        )
    await db.execute("DELETE FROM dataset_tables WHERE document_id = %s", (document_id,))
    return len(rows)


async def other_documents_with_original(
    db: AsyncDb, document_id: UUID, storage_key: str
) -> int:
    """Count the other document rows that point at the same stored original."""
    count = await db.query_value(
        "SELECT count(*) FROM documents WHERE storage_key = %s AND id <> %s",
        (storage_key, document_id),
    )
    return int(count or 0)


async def delete_document_row(db: AsyncDb, collection_id: UUID, document_id: UUID) -> bool:
    """Delete the document row (its jobs and summaries go with it). False when it was gone."""
    removed = await db.execute(
        "DELETE FROM documents WHERE id = %s AND collection_id = %s", (document_id, collection_id)
    )
    return removed > 0


async def drop_collection_role(db: AsyncDb, collection_id: UUID) -> bool:
    """Drop the collection's table-reading role (migration 0008). False when it never existed."""
    role = collection_role(collection_id)
    if await db.query_one("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)) is None:
        return False
    name = sql.Identifier(role)
    await db.execute(sql.SQL("DROP OWNED BY {}").format(name))
    await db.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(name))
    return True


async def delete_collection_row(db: AsyncDb, collection_id: UUID) -> bool:
    """Delete the collection row; its conversations and other rows go with it by cascade."""
    return await db.execute("DELETE FROM collections WHERE id = %s", (collection_id,)) > 0
