"""Queries for document titles (documents.title and title_identity, migration 0013)."""

from app.db.database import Db


def stored_title(db: Db, document_id: str, identity: str) -> str | None:
    """Return the document's title when it was read from the same text, else None."""
    row = db.query_one(
        "SELECT title FROM documents WHERE id = %s AND title_identity = %s",
        (document_id, identity),
    )
    return None if row is None or row["title"] is None else str(row["title"])


def store_title(db: Db, document_id: str, title: str, identity: str) -> None:
    """Store the document's title and the identity of the text it was read from."""
    db.execute(
        "UPDATE documents SET title = %s, title_identity = %s WHERE id = %s",
        (title, identity, document_id),
    )
