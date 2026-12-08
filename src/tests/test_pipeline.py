"""Tests for chunking and stable chunk IDs. Pure functions; no services."""

import io
import zipfile
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, TableCell, TableData
from llama_index.core import Document
from llama_index.core.schema import TextNode
from pypdf import PdfWriter

from app.config.settings import get_settings
from app.rag.services import ingest_pipeline
from app.rag.services.ingest_pipeline import (
    MarkdownTableProvider,
    _docling_chunks,
    _docling_page_count,
    _first_page,
    build_chunks,
    build_docling_chunks,
    chunk_id_for,
    extract_pages,
    is_docling_suffix,
    tidy_text,
    uses_docling,
)


def test_split_text_respects_size_and_sentence_boundaries() -> None:
    sentence = "This is a sentence."
    chunks = build_chunks("doc-1", [" ".join([sentence] * 100)], get_settings())
    assert len(chunks) > 1
    assert all(len(chunk.text) <= get_settings().chunk_chars for chunk in chunks)
    for chunk in chunks:
        assert chunk.text.startswith(sentence)
        assert chunk.text.endswith(sentence)


def test_tidy_text_keeps_line_and_paragraph_breaks() -> None:
    """Spaces collapse inside a line; lines stay apart and blank-line runs become one."""
    text = "Contents\n\n  CHAPTER I.   Mrs. Stevens\n CHAPTER II. Mr. Gill\n\n\n\n\u201cHi,\u201d"
    expected = "Contents\n\nCHAPTER I. Mrs. Stevens\nCHAPTER II. Mr. Gill\n\n\u201cHi,\u201d"
    assert tidy_text(text) == expected


def test_plain_text_chunks_keep_their_line_breaks() -> None:
    """H06 (2026-12-08): table-of-contents lines stay on their own lines inside a chunk."""
    text = "Contents\n\nCHAPTER XXI. Mr. Beverley\nCHAPTER XXII. Mr. Beverley Moves On"
    chunks = build_chunks("doc-1", [text], get_settings())
    assert chunks[0].text == text


def test_chunk_ids_ignore_line_breaks() -> None:
    """IDs hash the normalized text, so a chunk keeps its ID whether its breaks are kept."""
    assert chunk_id_for("d", 1, 0, "a\n\nb c") == chunk_id_for("d", 1, 0, "a b c")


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


def test_chunk_positions_follow_document_order() -> None:
    """Each chunk's position counts across pages, so the document can be read back in order."""
    chunks = build_chunks("doc-1", ["first page", "second page"], get_settings())
    assert [c.position for c in chunks] == [0, 1]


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


def _docling_node(text: str, page: int, headings: list[str] | None = None) -> TextNode:
    """Build a node shaped like DoclingNodeParser output: provenance and headings in metadata."""
    metadata = {"doc_items": [{"prov": [{"page_no": page}]}]}
    if headings:
        metadata["headings"] = headings
    return TextNode(text=text, metadata=metadata)


def test_every_type_docling_reads_goes_to_docling() -> None:
    """Docling reads plain text and EPUB too; only types it cannot read use the plain reader."""
    for suffix in (".PDF", ".docx", ".png", ".JPG", ".CSV", ".xls", ".md", ".txt", ".epub"):
        assert is_docling_suffix(suffix), suffix
    assert not is_docling_suffix(".json")
    assert not is_docling_suffix(".xyz")


@pytest.mark.parametrize(
    ("suffix", "text", "expected"),
    [
        (".txt", b"# Title\nbody\n## Section\nbody", True),
        (".TXT", b"#\tTitle\n\n### Part\nbody", True),
        (".txt", b"# Only one heading\nbody", False),
        (".txt", b"CHAPTER I.\nTitle\n\nbody\nCHAPTER II.\nbody", False),
        (".txt", b"#hashtag\n#another\nnot headings", False),
        (".md", b"no headings at all", True),
        (".pdf", b"", True),
        (".xyz", b"# A\n# B", False),
    ],
)
def test_txt_uses_docling_only_with_markdown_headings(suffix: str, text: bytes,
                                                      expected: bool) -> None:
    """Owner, 2026-12-08: a .txt goes to Docling only when it has two or more Markdown headings."""
    assert uses_docling(suffix, text) is expected


def test_docling_chunks_keep_page_numbers_headings_and_stable_ids() -> None:
    """Each chunk keeps its page and heading path, and its ID repeats for the same input."""
    nodes = [
        _docling_node("Revenue grew.", 2, ["Results", "Sales"]), _docling_node("Costs fell.", 2),
        _docling_node("Appendix.", 5),
    ]
    first = _docling_chunks("doc-1", nodes)
    second = _docling_chunks("doc-1", nodes)
    assert [chunk.page for chunk in first] == [2, 2, 5]
    assert first[0].headings == "Results > Sales"
    assert first[1].headings == ""
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_docling_chunks_number_positions_in_document_order() -> None:
    """Docling chunks get increasing positions, so chunks on one page keep their order."""
    nodes = [
        _docling_node("A.", 1), _docling_node("  ", 1), _docling_node("B.", 1),
        _docling_node("C.", 2),
    ]
    assert [chunk.position for chunk in _docling_chunks("doc-1", nodes)] == [0, 1, 2]


def test_docling_chunks_skip_blank_text() -> None:
    """A node with only whitespace produces no chunk."""
    assert _docling_chunks("doc-1", [_docling_node("   ", 1)]) == []


def test_first_page_falls_back_to_one_without_provenance() -> None:
    """Nodes without page provenance, such as DOCX, are recorded on page 1."""
    assert _first_page({}) == 1
    assert _first_page({"doc_items": [{"prov": []}]}) == 1


def test_first_page_uses_the_lowest_page_of_a_chunk() -> None:
    """A chunk that spans pages is cited from its first page."""
    metadata = {"doc_items": [{"prov": [{"page_no": 4}]}, {"prov": [{"page_no": 3}]}]}
    assert _first_page(metadata) == 3


def test_build_docling_chunks_reads_then_chunks_and_counts_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Docling path converts the file, parses nodes, and reports the highest chunk page."""
    seen: dict[str, object] = {}

    def fake_load(path: Path) -> list[Document]:
        seen["suffix"] = path.suffix
        seen["existed"] = path.exists()
        return [Document(text='{"pages": {"1": {}, "2": {}, "3": {}}}')]

    def fake_parse(documents: list[Document], settings: object) -> list[TextNode]:
        seen["documents"] = len(documents)
        return [_docling_node("First page.", 1), _docling_node("Third page.", 3)]

    monkeypatch.setattr(ingest_pipeline, "_load_docling_documents", fake_load)
    monkeypatch.setattr(ingest_pipeline, "_parse_docling_nodes", fake_parse)

    pages, chunks = build_docling_chunks("doc-1", b"%PDF", ".PDF", get_settings())

    assert seen == {"suffix": ".pdf", "existed": True, "documents": 1}
    assert pages == 3
    assert [chunk.page for chunk in chunks] == [1, 3]


def test_docling_page_count_counts_blank_pages_from_the_page_table() -> None:
    """Blank pages count toward the document's pages even though they produce no chunks."""
    document = Document(text='{"pages": {"1": {}, "2": {}}}')
    assert _docling_page_count([document]) == 2


def test_docling_page_count_is_one_without_a_page_table() -> None:
    """A DOCX or other file without a page table counts as one section, as before."""
    assert _docling_page_count([Document(text='{"pages": {}}')]) == 1


def _table_document() -> DoclingDocument:
    """Build a Docling document with one 2x3 table: a header row and one data row."""
    cells = [
        TableCell(
            text=text, start_row_offset_idx=row, end_row_offset_idx=row + 1,
            start_col_offset_idx=col, end_col_offset_idx=col + 1, column_header=row == 0,
        )
        for row, values in enumerate([["Model", "B-1", "R-L"], ["RAG-Seq.", "44.2", "40.8"]])
        for col, text in enumerate(values)
    ]
    doc = DoclingDocument(name="t")
    doc.add_table(data=TableData(num_rows=2, num_cols=3, table_cells=cells))
    return doc


def test_tables_are_chunked_as_markdown_with_their_header_row() -> None:
    """Each value stays under its column heading instead of "row, column = value" text."""
    doc = _table_document()
    serializer = MarkdownTableProvider().get_serializer(doc)
    text = serializer.serialize(item=doc.tables[0]).text
    lines = [line.replace(" ", "") for line in text.splitlines()]
    assert lines[0] == "|Model|B-1|R-L|"
    assert lines[2] == "|RAG-Seq.|44.2|40.8|"
    assert "=" not in text


def test_hybrid_chunker_uses_the_markdown_table_serializer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chunker gets the Markdown provider and repeats a split table's header."""
    captured: dict = {}
    monkeypatch.setattr(ingest_pipeline, "HybridChunker", lambda **kwargs: captured.update(kwargs))
    ingest_pipeline._hybrid_chunker.cache_clear()
    ingest_pipeline._hybrid_chunker("tok", 99)
    ingest_pipeline._hybrid_chunker.cache_clear()
    assert isinstance(captured["serializer_provider"], MarkdownTableProvider)
    assert captured["repeat_table_header"] is True


def test_table_cards_become_chunks_one_page_per_sheet() -> None:
    """Each sheet's card texts become chunks on that sheet's page, headed by the sheet name."""
    from app.rag.structured.table_query import TableCard

    cards = [TableCard("annual", ["card a", "values a"]), TableCard("q1", ["card b"])]
    chunks = ingest_pipeline.build_table_card_chunks("doc-1", cards)
    assert [(c.page, c.text, c.headings) for c in chunks] == [
        (1, "card a", "annual"), (1, "values a", "annual"), (2, "card b", "q1"),
    ]
    assert len({c.chunk_id for c in chunks}) == 3

