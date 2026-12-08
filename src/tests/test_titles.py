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


@pytest.mark.parametrize(
    ("headings", "kind"),
    [
        ("RAPTOR > References", "references"),
        ("7 References", "references"),
        ("Bibliography", "references"),
        ("3 Method > Retrieval references in context", "body"),
        ("", "body"),
    ],
)
def test_section_kind_marks_reference_lists_only(headings: str, kind: str) -> None:
    """Only a heading that is a reference list marks the chunk; other headings are body."""
    assert titles.section_kind(headings) == kind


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


def test_titles_are_cleaned_to_one_line_without_quotes() -> None:
    """The model's reply is trimmed to one line and its quotes removed."""
    assert titles.clean_title('  "The Red House\n Mystery" ') == "The Red House Mystery"


def test_read_title_runs_title_extractor_under_its_usage_stage(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """TitleExtractor gets the first chunks; its calls are logged as stage title_extract."""
    from app.observability.metrics import current_stage

    seen: dict[str, Any] = {}

    class FakeExtractor:
        """Records what it reads and the usage stage it runs in."""

        def __init__(self, **kwargs: Any) -> None:
            seen["nodes"] = kwargs["nodes"]

        def extract(self, nodes: list) -> list[dict[str, str]]:
            seen["stage"] = current_stage()
            return [{"document_title": "Title"} for _ in nodes]

    monkeypatch.setattr(titles, "TitleExtractor", FakeExtractor)
    monkeypatch.setattr(titles, "build_llm", lambda settings, model=None: "llm")
    assert titles.read_title(Settings(_env_file=None), ["a", "b"], "m") == "Title"
    assert seen == {"nodes": 2, "stage": "title_extract"}


def test_title_reader_sees_each_chunk_with_its_headings() -> None:
    """CRAG (2026-12-08): Docling keeps the paper's title line in headings, not the text."""
    assert titles.title_text("Shi-Qi Yan, ...", "Corrective Retrieval Augmented Generation") == (
        "Corrective Retrieval Augmented Generation\n\nShi-Qi Yan, ..."
    )
    assert titles.title_text("Chapter one.", "") == "Chapter one."
