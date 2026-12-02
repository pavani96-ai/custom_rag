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
        indexing,
        "record_failure",
        lambda conn, j, d, message="": calls["failure"].append((d, message)),
    )
    return calls


def run(storage, embedder, search, status="queued"):  # type: ignore[no-untyped-def]
    """Run one indexing job with fixed IDs."""
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = (status,)
    job = indexing.IndexJob(
        job_id="job-1",
        document_id="doc-1",
        collection_id="col-1",
        workspace_id=WORKSPACE,
        filename="report.pdf",
        storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        conn=conn,
        storage=storage,
        embedder=embedder,
        search=search,
        job=job,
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
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("queued",)
    job = indexing.IndexJob(
        job_id="job-1",
        document_id="doc-1",
        collection_id="col-1",
        workspace_id=WORKSPACE,
        filename="scan.pdf",
        storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        conn=conn,
        storage=storage,
        embedder=FakeEmbedder(),
        search=search,
        job=job,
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

    def fake_ocr(data: bytes, settings: Settings) -> list[str]:
        """Record the call and return one page of handwritten text."""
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
    monkeypatch.setattr(indexing, "ocr_pages", lambda data, cfg: ocr_calls.append(1) or [])

    assert run_with_settings(storage, get_settings()) == 0
    assert ocr_calls == []
    assert recorded["failure"] == [("doc-1", indexing.NO_TEXT_MESSAGE)]
