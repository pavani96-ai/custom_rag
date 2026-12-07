"""Queries for cached generic document summaries (table document_summaries, migration 0012)."""

import psycopg


def cached_summary(conn: psycopg.Connection, document_id: str, identity: str) -> str | None:
    """Return the stored summary for the document and identity, or None when there is none."""
    row = conn.execute(
        "SELECT text FROM document_summaries WHERE document_id = %s AND identity = %s",
        (document_id, identity),
    ).fetchone()
    return None if row is None else str(row[0])


def store_summary(
    conn: psycopg.Connection, document_id: str, identity: str, model: str, text: str
) -> None:
    """Store a generic summary; an existing row with the same identity is kept."""
    conn.execute(
        "INSERT INTO document_summaries (document_id, identity, model, text) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (document_id, identity) DO NOTHING",
        (document_id, identity, model, text),
    )
