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


def pdf_with_title(title: str | None) -> bytes:
    """Return a one-page PDF whose metadata title is `title` (none when None)."""
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    if title is not None:
        writer.add_metadata({"/Title": title})
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_embedded_title_is_used_only_when_it_looks_like_a_title() -> None:
    """A real PDF title is taken; short, tool-default, file-name, and non-PDF cases are not."""
    real = "Measuring How AI Agents Persuade and Negotiate"
    assert titles.embedded_title(pdf_with_title(real), ".pdf") == real
    for bad in ["Report", "Microsoft Word - draft notes final", "paper_final_v2.docx here now"]:
        assert titles.embedded_title(pdf_with_title(bad), ".pdf") == ""
    assert titles.embedded_title(pdf_with_title(None), ".pdf") == ""
    assert titles.embedded_title(b"not a pdf", ".pdf") == ""
    assert titles.embedded_title(pdf_with_title(real), ".txt") == ""


def test_embedded_title_skips_the_model(stored: FakeDb, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an embedded title the model is not called, and the title is stored."""
    def fail(settings: Settings, texts: list[str], model: str) -> str:
        """Fail the test if the model is asked."""
        raise AssertionError("model called")

    monkeypatch.setattr(titles, "read_title", fail)
    db: Any = None
    settings = Settings(_env_file=None)
    title = titles.document_title(db, "d2", ["Ada Lovelace"], settings, "A Real Title")
    assert title == "A Real Title"
    assert stored.rows["d2"][0] == "A Real Title"
