"""Tests for chunking and stable chunk IDs. Pure functions; no services."""

import io
import zipfile

from pypdf import PdfWriter

from app.config.settings import get_settings
from app.rag.pipeline import (
    build_chunks,
    chunk_id_for,
    extract_pages,
)


def test_split_text_respects_size_and_sentence_boundaries() -> None:
    sentence = "This is a sentence."
    chunks = build_chunks("doc-1", [" ".join([sentence] * 100)], get_settings())
    assert len(chunks) > 1
    assert all(len(chunk.text) <= get_settings().chunk_chars for chunk in chunks)
    for chunk in chunks:
        assert chunk.text.startswith(sentence)
        assert chunk.text.endswith(sentence)


def test_empty_pages_produce_no_chunks() -> None:
    """Blank pages, such as scans without a text layer, add no chunks."""
    assert build_chunks("doc-1", ["", "   \n  "], get_settings()) == []


def test_chunk_ids_are_stable_for_same_input() -> None:
    """The same document, page, index, and text always give the same ID."""
    first = build_chunks("doc-1", ["alpha beta gamma"], get_settings())
    second = build_chunks("doc-1", ["alpha beta gamma"], get_settings())
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_same_text_on_different_pages_gets_distinct_ids() -> None:
    """Repeated text at different locations keeps distinct chunk IDs."""
    assert chunk_id_for("doc-1", 1, 0, "same") != chunk_id_for("doc-1", 2, 0, "same")


def test_pages_are_numbered_from_one() -> None:
    """Chunk page numbers start at 1 to match the PDF viewer."""
    chunks = build_chunks("doc-1", ["first page", "second page"], get_settings())
    assert [c.page for c in chunks] == [1, 2]


def test_extract_pages_counts_blank_pdf_pages() -> None:
    """A blank PDF yields one empty string per page."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    assert extract_pages(buffer.getvalue(), ".pdf") == ["", ""]


def test_extract_pages_reads_plain_text_as_one_page() -> None:
    """A file type without a page structure, such as plain text, comes back as one section."""
    assert extract_pages(b"Hello world.", ".txt") == ["Hello world."]


def test_extract_pages_reads_word_documents() -> None:
    """A DOCX file yields its paragraph text, using the docx2txt dependency."""
    buffer = io.BytesIO()
    body = "<w:p><w:r><w:t>Quarterly revenue grew.</w:t></w:r></w:p>"
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml = f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>'
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    assert extract_pages(buffer.getvalue(), ".docx") == ["Quarterly revenue grew."]
