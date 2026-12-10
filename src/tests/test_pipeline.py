"""Tests for chunking and stable chunk IDs. Pure functions; no services."""


from app.config.settings import get_settings
from app.rag.services import ingest_pipeline
from app.rag.services.ingest_pipeline import (
    build_chunks,
    extract_pages,
)


def test_empty_pages_produce_no_chunks() -> None:
    """Blank pages, such as scans without a text layer, add no chunks."""
    assert build_chunks("doc-1", ["", "   \n  "], get_settings()) == []


def test_chunk_ids_are_stable_for_same_input() -> None:
    """The same document, page, index, and text always give the same ID."""
    first = build_chunks("doc-1", ["alpha beta gamma"], get_settings())
    second = build_chunks("doc-1", ["alpha beta gamma"], get_settings())
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_extract_pages_reads_plain_text_as_one_page() -> None:
    """A file type without a page structure, such as plain text, comes back as one section."""
    assert extract_pages(b"Hello world.", ".txt") == ["Hello world."]


def test_table_cards_become_chunks_one_page_per_sheet() -> None:
    """Each sheet's card texts become chunks on that sheet's page, headed by the sheet name."""
    from app.rag.structured.table_cards import TableCard

    cards = [TableCard("annual", ["card a", "values a"]), TableCard("q1", ["card b"])]
    chunks = ingest_pipeline.build_table_card_chunks("doc-1", cards)
    assert [(c.page, c.text, c.headings) for c in chunks] == [
        (1, "card a", "annual"), (1, "values a", "annual"), (2, "card b", "q1"),
    ]
    assert len({c.chunk_id for c in chunks}) == 3
