"""Tests for the indexing job. Database status writes are replaced by recorders."""

import io
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from opensearchpy import NotFoundError
from pypdf import PdfWriter

from app.config.settings import Settings, get_settings
from app.rag.ingestion import indexing
from app.rag.storage.document_storage import LocalStorage

WORKSPACE = "00000000-0000-4000-8000-000000000002"


class FakeEmbedder:
    """Returns a fixed vector per text and records the batch sizes it was given."""

    dimension = 4

    def __init__(self) -> None:
        self.batches: list[int] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a vector per text without loading a model."""
        self.batches.append(len(texts))
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def text_pdf() -> bytes:
    """Return a one-page PDF with no text layer, which yields zero chunks."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def no_title_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace title reading with a fixed title, so no test makes a model call."""
    calls: list[str] = []
    monkeypatch.setattr(
        indexing, "document_title",
        lambda db, document_id, texts, settings: calls.append(document_id) or "A Title",
    )
    return calls


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Replace the database status writes with recorders."""
    calls: dict[str, list] = {"status": [], "success": [], "failure": []}
    monkeypatch.setattr(indexing, "set_status", lambda db, j, d, s: calls["status"].append(s))
    monkeypatch.setattr(
        indexing, "record_success", lambda db, j, d, pages: calls["success"].append(pages)
    )
    monkeypatch.setattr(
        indexing, "record_failure",
        lambda db, j, d, message="": calls["failure"].append((d, message)),
    )
    return calls


def run(storage, embedder, search, status="queued"):  # type: ignore[no-untyped-def]
    """Run one indexing job with fixed IDs."""
    db = MagicMock()
    db.query_value.return_value = status
    job = indexing.IndexJob(
        job_id="job-1", document_id="doc-1", collection_id="col-1", workspace_id=WORKSPACE,
        filename="report.pdf", storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        db=db, storage=storage, embedder=embedder, search=search, job=job,
        settings=get_settings(),
    )


@pytest.mark.parametrize("status", ["queued", "failed"])
def test_document_without_text_is_marked_failed(
    tmp_path: Path, recorded: dict[str, list], status: str
) -> None:
    """A file with no text layer fails with a clear message and writes no chunks."""
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.pdf", text_pdf())
    embedder = FakeEmbedder()
    search = Mock()
    search.count.side_effect = NotFoundError(404, "index_not_found_exception")
    assert run(storage, embedder, search, status=status) == 0
    assert recorded["failure"] == [("doc-1", indexing.NO_TEXT_MESSAGE)]
    assert recorded["success"] == []
    assert recorded["status"] == ["running"]
    assert embedder.batches == []


def test_missing_original_marks_failure(tmp_path, recorded) -> None:  # type: ignore[no-untyped-def]
    """A missing original is recorded as a failed job, and the error is re-raised."""
    with pytest.raises(Exception):
        run(LocalStorage(tmp_path), FakeEmbedder(), Mock())
    assert [doc for doc, _ in recorded["failure"]] == ["doc-1"]
    assert recorded["success"] == []


def test_ready_document_reuses_existing_chunks(tmp_path: Path, recorded: dict[str, list]) -> None:
    embedder = FakeEmbedder()

    search = Mock()
    search.count.return_value = {"count": 3, "_shards": {"failed": 0}}
    assert run(LocalStorage(tmp_path), embedder, search, status="ready") == 3
    search.count.assert_called_once_with(
        index=get_settings().opensearch_index_name,
        body={"query": {"term": {"metadata.source_document_id.keyword": "doc-1"}}},
    )

    assert recorded["status"] == ["succeeded"]
    assert recorded["failure"] == []
    assert embedder.batches == []


def ocr_settings() -> Settings:
    """Return settings with a Document AI processor configured, so OCR is allowed."""
    return get_settings().model_copy(update={"document_ai_processor_id": "proc-1"})


def run_with_settings(storage: LocalStorage, settings: Settings) -> int:
    """Run one indexing job with the given settings and a mocked OpenSearch client."""
    search = Mock()
    search.count.side_effect = NotFoundError(404, "index_not_found_exception")
    search.search.side_effect = NotFoundError(404, "index_not_found_exception")
    search.delete_by_query.return_value = {"deleted": 0}
    db = MagicMock()
    db.query_value.return_value = "queued"
    job = indexing.IndexJob(
        job_id="job-1", document_id="doc-1", collection_id="col-1", workspace_id=WORKSPACE,
        filename="scan.pdf", storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        db=db, storage=storage, embedder=FakeEmbedder(), search=search, job=job,
        settings=settings,
    )


def test_pdf_without_docling_text_is_read_with_document_ai(
    tmp_path: Path, recorded: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PDF Docling reads no text from goes to Document AI, once, and is then indexed."""
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.pdf", text_pdf())
    ocr_calls: list[int] = []
    written: list[int] = []

    def fake_ocr(data: bytes, settings: Settings, mime_type: str) -> list[str]:
        """Record the call and return one page of handwritten text."""
        assert mime_type == "application/pdf"
        ocr_calls.append(len(data))
        return ["handwritten page text"]

    monkeypatch.setattr(indexing, "ocr_pages", fake_ocr)
    monkeypatch.setattr(
        indexing, "_write_chunks",
        lambda emb, srch, chunks, job, cfg, title="": written.append(len(chunks)),
    )
    monkeypatch.setattr(indexing, "index_tables", lambda **kwargs: None)

    assert run_with_settings(storage, ocr_settings()) == 1
    assert len(ocr_calls) == 1
    assert written == [1]
    assert recorded["failure"] == []
    assert recorded["success"] == [1]


def test_pdf_without_text_skips_document_ai_when_no_processor(
    tmp_path: Path, recorded: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a processor ID, Document AI is never called and the document fails as before."""
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.pdf", text_pdf())
    ocr_calls: list[int] = []
    monkeypatch.setattr(indexing, "ocr_pages", lambda data, cfg, mime: ocr_calls.append(1) or [])

    assert run_with_settings(storage, get_settings()) == 0
    assert ocr_calls == []
    assert recorded["failure"] == [("doc-1", indexing.NO_TEXT_MESSAGE)]


def test_image_ocr_uses_its_own_mime_type() -> None:
    """Images go to Document AI as images; other files are not OCR candidates."""
    settings = ocr_settings()
    assert indexing._ocr_enabled("collections/c/originals/a.PNG", settings)
    assert indexing._ocr_enabled("collections/c/originals/a.jpg", settings)
    assert not indexing._ocr_enabled("collections/c/originals/a.docx", settings)
    assert indexing.OCR_MIME_TYPES[indexing._suffix("x/a.JPEG")] == "image/jpeg"


def _readers(
    monkeypatch: pytest.MonkeyPatch, docling: object
) -> dict[str, int]:
    """Fake Docling (a chunk list, or an exception to raise) and the plain reader; count calls."""
    calls = {"docling": 0, "plain": 0}

    def fake_docling(*args: object) -> tuple[int, list[str]]:
        calls["docling"] += 1
        if isinstance(docling, Exception):
            raise docling
        return 1, list(docling)  # type: ignore[call-overload]

    def fake_plain(*args: object) -> tuple[int, list[str]]:
        calls["plain"] += 1
        return 1, ["plain chunk"]

    monkeypatch.setattr(indexing, "build_docling_chunks", fake_docling)
    monkeypatch.setattr(indexing, "_plain_chunks", fake_plain)
    return calls


HEADED_TEXT = b"# Part one\nText.\n\n## Chapter 1\nMore text.\n"


@pytest.mark.parametrize(
    ("suffix", "docling", "reader", "calls"),
    [
        (".txt", ["c"], "docling", {"docling": 1, "plain": 0}),
        (".epub", ["c"], "docling", {"docling": 1, "plain": 0}),
        (".xyz", ["c"], "plain", {"docling": 0, "plain": 1}),
        (".txt", [], "plain", {"docling": 1, "plain": 1}),
        (".pdf", [], "docling", {"docling": 1, "plain": 0}),
        (".txt", RuntimeError("conversion failed"), "docling_fallback", {"docling": 1, "plain": 1}),
        (".pdf", RuntimeError("conversion failed"), "docling_fallback", {"docling": 1, "plain": 1}),
        (".png", RuntimeError("conversion failed"), "docling_fallback", {"docling": 1, "plain": 0}),
    ],
)
def test_plain_reader_only_when_docling_cannot_read_the_file(
    monkeypatch: pytest.MonkeyPatch, suffix: str, docling: object, reader: str,
    calls: dict[str, int],
) -> None:
    """Owner, 2026-12-08: Docling first; the plain reader only when Docling cannot read a file.

    A PDF Docling reads no text from stays empty for Document AI; an image Docling fails on
    also goes to Document AI, never to the plain reader. The .txt cases have Markdown headings.
    """
    counted = _readers(monkeypatch, docling)
    assert indexing._parsed(HEADED_TEXT, suffix, "d", ocr_settings())[2] == reader
    assert counted == calls


def test_a_txt_without_markdown_headings_skips_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plain-text titles give Docling no structure, so such a .txt goes to the sentence splitter."""
    counted = _readers(monkeypatch, ["c"])
    novel = b"CHAPTER I.\nMR. GILLINGHAM ARRIVES\n\nIn the drowsy heat of the summer afternoon"
    assert indexing._parsed(novel, ".txt", "d", ocr_settings())[2] == "plain"
    assert counted == {"docling": 0, "plain": 1}


def test_a_pdf_with_no_text_layer_is_read_by_document_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader name is ocr when Docling finds no text and Document AI reads the pages."""
    monkeypatch.setattr(indexing, "_load_chunks", lambda *args: (1, [], "docling"))
    monkeypatch.setattr(indexing, "_ocr_chunks", lambda *args: (1, ["ocr text"]))
    job = indexing.IndexJob("j", "d", "c", WORKSPACE, "a", "k/a.pdf")
    assert indexing._readable_chunks(b"", job, ocr_settings())[2] == "ocr"


def test_docling_does_no_ocr() -> None:
    """Docling reads text layers only; Document AI is the one OCR engine (RapidOCR removed)."""
    from docling.datamodel.base_models import InputFormat

    from app.rag.services import ingest_pipeline as pipeline

    converter = pipeline._docling_converter()
    for fmt in (InputFormat.PDF, InputFormat.IMAGE):
        assert converter.format_to_options[fmt].pipeline_options.do_ocr is False


def _csv_bytes(rows: int) -> bytes:
    """Build a small sales CSV with the given number of data rows."""
    body = [f"T{i},{'East' if i % 2 else 'West'},{i}.5" for i in range(rows)]
    lines = ["ticker,region,revenue", *body]
    return ("\n".join(lines) + "\n").encode()


written: list = []  # chunks the last run_table call wrote
OLD_CARDS = [("old-card", "Table file sales.csv, sheet sales: 4 rows.")]
CARD_TEXTS = ["Table file sales.csv, sheet sales: 5 rows.\n  - ticker (TEXT)", "ticker: T0"]


def fake_cards(db: object, document_id: str, filename: str, max_values: int, max_chars: int):
    """Return one sheet's card, as table_cards would read it from the stored tables."""
    from app.rag.structured.table_query import TableCard

    assert (document_id, filename) == ("doc-1", "sales.csv")
    return [TableCard("sales", list(CARD_TEXTS))]


def run_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tables: object, status: str = "queued"
) -> tuple[int, FakeEmbedder, Mock, list[str]]:
    """Index a CSV with the table import replaced; return the count, embedder, search, deletes.

    Each delete is ("all", document) or ("ids", sorted chunk IDs); the earlier run wrote
    OLD_CARDS.
    """
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.csv", _csv_bytes(5))
    cleared: list = []
    monkeypatch.setattr(
        indexing, "delete_document_chunks",
        lambda search, doc, s: cleared.append(("all", doc)) or 0,
    )
    monkeypatch.setattr(
        indexing, "delete_chunk_ids",
        lambda search, ids, s: cleared.append(("ids", sorted(ids))) or 0,
    )
    monkeypatch.setattr(indexing, "load_all_chunks", lambda search, doc, s: list(OLD_CARDS))
    written.clear()

    def fake_tables(**kwargs: object) -> object:
        if isinstance(tables, Exception):
            raise tables
        return tables

    monkeypatch.setattr(indexing, "index_tables", fake_tables)
    monkeypatch.setattr(
        indexing, "_write_chunks",
        lambda emb, srch, chunks, job, cfg, title="": written.extend(chunks),
    )
    monkeypatch.setattr(indexing, "count_chunks", lambda search, doc, cfg: 7)
    monkeypatch.setattr(indexing, "table_cards", fake_cards)
    db = MagicMock()
    db.query_value.return_value = status
    job = indexing.IndexJob(
        "job-1", "doc-1", "col-1", WORKSPACE, "sales.csv", "collections/col-1/originals/abc.csv"
    )
    embedder, search = FakeEmbedder(), Mock()
    count = indexing.index_document(
        db=db, storage=storage, embedder=embedder, search=search, job=job,
        settings=get_settings(),
    )
    return count, embedder, search, cleared


def test_table_file_is_stored_as_tables_and_a_table_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A CSV gets typed tables plus its table-card chunks, not its rows; old cards are replaced."""
    count, _, _, cleared = run_table(tmp_path, monkeypatch, ["ds_sales"])
    assert count == len(written) == 2
    assert [chunk.text for chunk in written] == CARD_TEXTS
    assert {chunk.headings for chunk in written} == {"sales"}
    assert cleared == [("ids", ["old-card"])]
    assert recorded["success"] == [1]
    assert recorded["failure"] == []


def test_unreadable_table_file_fails_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A table the parser rejects is marked failed with the parser's reason, not "no text"."""
    count, _, _, cleared = run_table(tmp_path, monkeypatch, ValueError("too many columns"))
    assert count == 0
    assert cleared == []  # its tables are untouched, so its old cards stay searchable
    assert recorded["failure"] == [
        ("doc-1", indexing.TABLE_UNREADABLE.format(error="too many columns"))
    ]
    assert recorded["success"] == []


def test_table_file_with_no_rows_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A table file that stores no table is not shown as ready."""
    _, _, _, cleared = run_table(tmp_path, monkeypatch, [])
    assert recorded["failure"] == [("doc-1", indexing.TABLE_EMPTY)]
    assert cleared == [("all", "doc-1")]


def test_ready_table_file_is_reused_when_tables_and_chunks_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A ready CSV with stored tables and chunks is reused without importing again."""
    count, embedder, _, cleared = run_table(
        tmp_path, monkeypatch, AssertionError("must not import again"), status="ready"
    )
    assert count == 7
    assert recorded["status"] == ["succeeded"]
    assert cleared == [] and embedder.batches == [] and written == []


def test_chunk_metadata_carries_the_title_and_section_kind() -> None:
    """Search filters read document_title and section_kind; neither is embedded (2026-12-08)."""
    job = indexing.IndexJob("j", "d", "c", WORKSPACE, "raptor.pdf", "k.pdf")
    body = indexing.Chunk("id-1", 3, "Lewis et al. 2020.", headings="RAPTOR > References")
    node = indexing._chunk_node(body, job, "RAPTOR: Recursive Abstractive Processing")
    assert node.metadata["document_title"] == "RAPTOR: Recursive Abstractive Processing"
    assert node.metadata["section_kind"] == "references"
    assert "document_title" in node.excluded_embed_metadata_keys
    assert "section_kind" in node.excluded_embed_metadata_keys


def _chunk(chunk_id: str) -> object:
    """Build one chunk with the given ID."""
    from app.rag.services.ingest_pipeline import Chunk

    return Chunk(chunk_id, 1, f"text of {chunk_id}")


def replace_chunks(
    monkeypatch: pytest.MonkeyPatch, events: list, old: list[str], new: list[str],
    write_error: bool = False, undo_error: bool = False,
) -> None:
    """Run _replace_chunks over an earlier run's IDs, recording writes and deletes in order."""

    def write(emb: object, srch: object, chunks: list, job: object, cfg: object, title: str = ""):
        events.append(("write", [c.chunk_id for c in chunks]))
        if write_error:
            raise RuntimeError("embedding failed")

    def delete(search: object, ids: set[str], settings: object) -> int:
        events.append(("delete", sorted(ids)))
        if undo_error:
            raise RuntimeError("opensearch down")
        return len(ids)

    monkeypatch.setattr(indexing, "load_all_chunks", lambda s, d, c: [(i, "t") for i in old])
    monkeypatch.setattr(indexing, "_write_chunks", write)
    monkeypatch.setattr(indexing, "delete_chunk_ids", delete)
    job = indexing.IndexJob("j", "doc-1", "c", WORKSPACE, "a.pdf", "k.pdf")
    indexing._replace_chunks(
        FakeEmbedder(), Mock(), [_chunk(i) for i in new], job, get_settings(), "T"
    )


def test_reindex_writes_new_chunks_before_deleting_stale_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-08: old chunks stay until the new ones are written; only stale ones go."""
    events: list = []
    replace_chunks(monkeypatch, events, old=["a", "b"], new=["b", "c"])
    assert events == [("write", ["b", "c"]), ("delete", ["a"])]


def test_failed_reindex_keeps_the_old_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed write deletes only the new IDs that were not there before, never an old one."""
    events: list = []
    with pytest.raises(RuntimeError, match="embedding failed"):
        replace_chunks(monkeypatch, events, old=["a", "b"], new=["b", "c"], write_error=True)
    assert events == [("write", ["b", "c"]), ("delete", ["c"])]


def test_undo_failure_is_logged_and_the_write_error_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the undo fails too, it is logged and the original write error still surfaces."""
    logged: list[str] = []
    monkeypatch.setattr(indexing.logger, "exception", lambda event, **kw: logged.append(event))
    with pytest.raises(RuntimeError, match="embedding failed"):
        replace_chunks(monkeypatch, [], old=["a"], new=["c"], write_error=True, undo_error=True)
    assert logged == ["index_undo_failed"]
