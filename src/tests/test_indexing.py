"""Tests for the indexing job. Database status writes are replaced by recorders."""

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pypdf import PdfWriter

from app.config.settings import get_settings
from app.rag.ingestion import indexing
from app.rag.storage.document_storage import LocalStorage
from tests.chunk_fakes import FakeChunkStore

OLD_CARDS = [("old-card", "Table file sales.csv, sheet sales: 4 rows.")]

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
        lambda db, document_id, texts, settings, embedded="": (
            calls.append(document_id) or "A Title"
        ),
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


def run(storage, embedder, store, status="queued"):  # type: ignore[no-untyped-def]
    """Run one indexing job with fixed IDs."""
    db = MagicMock()
    db.query_value.return_value = status
    job = indexing.IndexJob(
        job_id="job-1", document_id="doc-1", collection_id="col-1", workspace_id=WORKSPACE,
        filename="report.pdf", storage_key="collections/col-1/originals/abc.pdf",
    )
    return indexing.index_document(
        db=db, storage=storage, embedder=embedder, store=store, job=job,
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
    assert run(storage, embedder, FakeChunkStore(), status=status) == 0
    assert recorded["failure"] == [("doc-1", indexing.NO_TEXT_MESSAGE)]
    assert recorded["success"] == []
    assert recorded["status"] == ["running"]
    assert embedder.batches == []


def test_ready_document_reuses_existing_chunks(tmp_path: Path, recorded: dict[str, list]) -> None:
    """A ready document that already has chunks is not embedded or written again."""
    embedder = FakeEmbedder()
    store = FakeChunkStore(count=3)
    assert run(LocalStorage(tmp_path), embedder, store, status="ready") == 3
    assert store.written == []

    assert recorded["status"] == ["succeeded"]
    assert recorded["failure"] == []
    assert embedder.batches == []


def _csv_bytes(rows: int) -> bytes:
    """Build a small sales CSV with the given number of data rows."""
    body = [f"T{i},{'East' if i % 2 else 'West'},{i}.5" for i in range(rows)]
    lines = ["ticker,region,revenue", *body]
    return ("\n".join(lines) + "\n").encode()


written: list = []  # chunks the last run_table call wrote
CARD_TEXTS = ["Table file sales.csv, sheet sales: 5 rows.\n  - ticker (TEXT)", "ticker: T0"]


def fake_cards(db: object, document_id: str, filename: str, max_values: int, max_chars: int):
    """Return one sheet's card, as table_cards would read it from the stored tables."""
    from app.rag.structured.table_cards import TableCard

    assert (document_id, filename) == ("doc-1", "sales.csv")
    return [TableCard("sales", list(CARD_TEXTS))]


def run_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tables: object, status: str = "queued"
) -> tuple[int, FakeEmbedder, FakeChunkStore, list]:
    """Index a CSV with the table import replaced; return the count, embedder, store, deletes.

    Each delete is ("all", document) or ("ids", sorted chunk IDs); the earlier run wrote
    OLD_CARDS.
    """
    storage = LocalStorage(tmp_path)
    storage.save("collections/col-1/originals/abc.csv", _csv_bytes(5))
    store = FakeChunkStore(existing=OLD_CARDS, count=7)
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
    monkeypatch.setattr(indexing, "table_cards", fake_cards)
    db = MagicMock()
    db.query_value.return_value = status
    job = indexing.IndexJob(
        "job-1", "doc-1", "col-1", WORKSPACE, "sales.csv", "collections/col-1/originals/abc.csv"
    )
    embedder = FakeEmbedder()
    count = indexing.index_document(
        db=db, storage=storage, embedder=embedder, store=store, job=job, settings=get_settings(),
    )
    cleared = [("all", doc) for doc in store.deleted_documents]
    cleared += [("ids", ids) for ids in store.deleted_ids]
    return count, embedder, store, cleared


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

    store = FakeChunkStore(
        existing=[(i, "t") for i in old], events=events,
        delete_error=RuntimeError("neo4j down") if undo_error else None,
    )
    monkeypatch.setattr(indexing, "_write_chunks", write)
    job = indexing.IndexJob("j", "doc-1", "c", WORKSPACE, "a.pdf", "k.pdf")
    indexing._replace_chunks(
        FakeEmbedder(), store, [_chunk(i) for i in new], job, get_settings(), "T"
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


def test_write_chunks_embeds_in_batches_and_writes_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunks are scanned, embedded EMBED_BATCH_SIZE at a time, and written with their metadata."""
    settings = get_settings().model_copy(update={"embed_batch_size": 2})
    monkeypatch.setattr(indexing, "InjectionScanner", lambda cfg: lambda nodes: nodes)
    embedder, store = FakeEmbedder(), FakeChunkStore()
    job = indexing.IndexJob("j", "doc-1", "col-1", WORKSPACE, "a.pdf", "k.pdf")
    indexing._write_chunks(
        embedder, store, [_chunk(name) for name in "abcde"], job, settings, "A Title"
    )
    assert embedder.batches == [2, 2, 1]
    assert [row["id"] for row in store.written] == list("abcde")
    first = store.written[0]
    assert first["text"] == "text of a" and first["embedding"] == [0.1, 0.2, 0.3, 0.4]
    assert first["metadata"]["collection_id"] == "col-1"
    assert first["metadata"]["source_document_id"] == "doc-1"
    assert first["metadata"]["document_title"] == "A Title"


def _paged_chunks(pages_with_text: list[int]) -> list:
    """One chunk on each of the given pages."""
    return [indexing.ingest_pipeline.Chunk(f"c{n}", n, f"text {n}") for n in pages_with_text]


def test_a_pdf_with_scanned_pages_is_refused(
    tmp_path: Path, recorded: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Half the pages have no text: the document fails with the scanned message, nothing written."""
    chunks = _paged_chunks([1, 2, 3, 4, 5])
    read = (10, chunks, "layout")
    monkeypatch.setattr(indexing, "_readable_chunks", lambda data, job, settings: read)
    storage, embedder, store = LocalStorage(tmp_path), FakeEmbedder(), FakeChunkStore()
    storage.save("collections/col-1/originals/abc.pdf", text_pdf())
    assert run(storage, embedder, store) == 0
    assert recorded["failure"] == [("doc-1", indexing.SCANNED_MESSAGE.format(empty=5, pages=10))]
    assert embedder.batches == [] and store.written == []


def test_a_pdf_with_one_blank_page_is_still_indexed(
    tmp_path: Path, recorded: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One empty page of ten is under the share limit, so the text pages are indexed."""
    chunks = _paged_chunks([1, 2, 3, 4, 5, 6, 7, 8, 9])
    read = (10, chunks, "layout")
    monkeypatch.setattr(indexing, "_readable_chunks", lambda data, job, settings: read)
    storage, embedder, store = LocalStorage(tmp_path), FakeEmbedder(), FakeChunkStore()
    storage.save("collections/col-1/originals/abc.pdf", text_pdf())
    assert run(storage, embedder, store) == 9
    assert recorded["failure"] == [] and recorded["success"] == [10]


def test_ocr_runs_only_when_it_is_switched_on_and_has_a_processor() -> None:
    """A text-less PDF goes to Document AI only with OCR_ENABLED and a processor ID."""
    settings = get_settings()
    key = "collections/c/originals/a.pdf"
    off = settings.model_copy(update={"ocr_enabled": False, "document_ai_processor_id": "p"})
    no_processor = settings.model_copy(update={"ocr_enabled": True, "document_ai_processor_id": ""})
    on = settings.model_copy(update={"ocr_enabled": True, "document_ai_processor_id": "p"})
    assert [indexing._ocr_enabled(key, s) for s in (off, no_processor, on)] == [False, False, True]
    assert indexing._ocr_enabled("collections/c/originals/a.txt", on) is False
