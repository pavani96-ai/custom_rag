"""Tests for document titles and section kinds at ingest. No model or database calls."""

from typing import Any

import pytest

from app.config.settings import Settings
from app.rag.ingestion import titles


class FakeDb:
    """Stands in for the documents table's title columns."""

    def __init__(self) -> None:
        """Start with no stored title."""
        self.rows: dict[str, tuple[str, str]] = {}


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> FakeDb:
    """Serve stored titles from memory."""
    db = FakeDb()

    def read(conn: Any, document_id: str, identity: str) -> str | None:
        """Return the title stored for the same identity."""
        row = db.rows.get(document_id)
        return row[0] if row and row[1] == identity else None

    def write(conn: Any, document_id: str, title: str, identity: str) -> None:
        """Store the title with its identity."""
        db.rows[document_id] = (title, identity)

    monkeypatch.setattr(titles, "stored_title", read)
    monkeypatch.setattr(titles, "store_title", write)
    return db


def test_title_is_read_once_then_reused_for_the_same_text(
    stored: FakeDb, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reindex with the same first chunks makes no model call; changed text reads again."""
    calls: list[list[str]] = []

    def fake_read(settings: Settings, texts: list[str], model: str) -> str:
        """Count the model call and return a title."""
        calls.append(texts)
        return "Self-RAG: Learning to Retrieve"

    monkeypatch.setattr(titles, "read_title", fake_read)
    settings = Settings(_env_file=None, title_extract_nodes=2)
    texts = ["Self-RAG: Learning to Retrieve", "Abstract", "Intro"]
    db: Any = None
    assert titles.document_title(db, "d1", texts, settings) == "Self-RAG: Learning to Retrieve"
    assert titles.document_title(db, "d1", texts, settings) == "Self-RAG: Learning to Retrieve"
    assert calls == [["Self-RAG: Learning to Retrieve", "Abstract"]]
    titles.document_title(db, "d1", ["New first page", "Abstract"], settings)
    assert len(calls) == 2


def test_a_failed_title_is_not_stored(stored: FakeDb, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty title (failed call) is not stored, so the next run asks again."""
    monkeypatch.setattr(titles, "read_title", lambda settings, texts, model: "")
    db: Any = None
    assert titles.document_title(db, "d1", ["text"], Settings(_env_file=None)) == ""
    assert stored.rows == {}
