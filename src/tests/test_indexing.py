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


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Replace the database status writes with recorders."""
    calls: dict[str, list] = {"status": [], "success": [], "failure": []}
    monkeypatch.setattr(indexing, "set_status", lambda conn, j, d, s: calls["status"].append(s))
    monkeypatch.setattr(
        indexing, "record_success", lambda conn, j, d, pages: calls["success"].append(pages)
    )
    monkeypatch.setattr(
        indexing, "record_failure",
        lambda conn, j, d, message="": calls["failure"].append((d, message)),
    )
    return calls


def run(storage, embedder, search, status="queued"):  # type: ignore[no-untyped-def]
    """Run one indexing job with fixed IDs."""
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = (status,)
    job = indexing.IndexJob(
        job_id="job-1", document_id="doc-1", collection_id="col-1", workspace_id=WORKSPACE,
        filename="report.pdf", storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        conn=conn, storage=storage, embedder=embedder, search=search, job=job,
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
    search.delete_by_query.return_value = {"deleted": 0}
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("queued",)
    job = indexing.IndexJob(
        job_id="job-1", document_id="doc-1", collection_id="col-1", workspace_id=WORKSPACE,
        filename="scan.pdf", storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        conn=conn, storage=storage, embedder=FakeEmbedder(), search=search, job=job,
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
        indexing, "_write_chunks", lambda emb, srch, chunks, job, cfg: written.append(len(chunks))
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


def test_docling_does_no_ocr() -> None:
    """Docling reads text layers only; Document AI is the one OCR engine (RapidOCR removed)."""
    from docling.datamodel.base_models import InputFormat

    from app.rag.services import pipeline

    converter = pipeline._docling_converter()
    for fmt in (InputFormat.PDF, InputFormat.IMAGE):
        assert converter.format_to_options[fmt].pipeline_options.do_ocr is False


def _csv_bytes(rows: int) -> bytes:
    """Build a small sales CSV with the given number of data rows."""
    body = [f"T{i},{'East' if i % 2 else 'West'},{i}.5" for i in range(rows)]
    lines = ["ticker,region,revenue", *body]
    return ("\n".join(lines) + "\n").encode()


written: list = []  # chunks the last run_table call wrote
CARD_TEXTS = ["Table file sales.csv, sheet sales: 5 rows.\n  - ticker (TEXT)", "ticker: T0"]


def fake_cards(conn: object, document_id: str, filename: str, max_values: int, max_chars: int):
    """Return one sheet's card, as table_cards would read it from the stored tables."""
    from app.rag.structured.table_schema import TableCard

    assert (document_id, filename) == ("doc-1", "sales.csv")
    return [TableCard("sales", list(CARD_TEXTS))]


def run_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tables: object, status: str = "queued"
) -> tuple[int, FakeEmbedder, Mock, list[str]]:
    """Index a CSV with the table import replaced; return the count, embedder, search, clears."""
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.csv", _csv_bytes(5))
    cleared: list[str] = []
    monkeypatch.setattr(
        indexing, "delete_document_chunks", lambda search, doc, s: cleared.append(doc) or 0
    )
    written.clear()

    def fake_tables(**kwargs: object) -> object:
        if isinstance(tables, Exception):
            raise tables
        return tables

    monkeypatch.setattr(indexing, "index_tables", fake_tables)
    monkeypatch.setattr(
        indexing, "_write_chunks", lambda emb, srch, chunks, job, cfg: written.extend(chunks)
    )
    monkeypatch.setattr(indexing, "count_chunks", lambda search, doc, cfg: 7)
    monkeypatch.setattr(indexing, "table_cards", fake_cards)
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = (status,)
    job = indexing.IndexJob(
        "job-1", "doc-1", "col-1", WORKSPACE, "sales.csv", "collections/col-1/originals/abc.csv"
    )
    embedder, search = FakeEmbedder(), Mock()
    count = indexing.index_document(
        conn=conn, storage=storage, embedder=embedder, search=search, job=job,
        settings=get_settings(),
    )
    return count, embedder, search, cleared


def test_table_file_is_stored_as_tables_and_a_table_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A CSV gets typed tables plus its table-card chunks, not its rows; old chunks are cleared."""
    count, _, _, cleared = run_table(tmp_path, monkeypatch, ["ds_sales"])
    assert count == len(written) == 2
    assert [chunk.text for chunk in written] == CARD_TEXTS
    assert {chunk.headings for chunk in written} == {"sales"}
    assert cleared == ["doc-1"]
    assert recorded["success"] == [1]
    assert recorded["failure"] == []


def test_unreadable_table_file_fails_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A table the parser rejects is marked failed with the parser's reason, not "no text"."""
    count, _, _, _ = run_table(tmp_path, monkeypatch, ValueError("too many columns"))
    assert count == 0
    assert recorded["failure"] == [
        ("doc-1", indexing.TABLE_UNREADABLE.format(error="too many columns"))
    ]
    assert recorded["success"] == []


def test_table_file_with_no_rows_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: dict[str, list]
) -> None:
    """A table file that stores no table is not shown as ready."""
    run_table(tmp_path, monkeypatch, [])
    assert recorded["failure"] == [("doc-1", indexing.TABLE_EMPTY)]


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
