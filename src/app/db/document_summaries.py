"""Queries for cached generic document summaries (table document_summaries, migration 0012)."""

from app.db.database import AsyncDb


async def cached_summary(db: AsyncDb, document_id: str, identity: str) -> str | None:
    """Return the stored summary for the document and identity, or None when there is none."""
    text = await db.query_value(
        "SELECT text FROM document_summaries WHERE document_id = %s AND identity = %s",
        (document_id, identity),
    )
    return None if text is None else str(text)


async def store_summary(
    db: AsyncDb, document_id: str, identity: str, model: str, text: str
) -> None:
    """Store a generic summary; an existing row with the same identity is kept."""
    await db.execute(
        "INSERT INTO document_summaries (document_id, identity, model, text) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (document_id, identity) DO NOTHING",
        (document_id, identity, model, text),
    )
