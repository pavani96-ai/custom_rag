"""Tests for the layout ingestor client and the chunks built from its blocks. No services."""

from typing import Any

import httpx
import pytest
from llmsherpa.readers import Document

from app.config.settings import Settings, get_settings
from app.rag.ingestion import indexing
from app.rag.providers import layout_reader
from app.rag.providers.layout_reader import LayoutIngestorError, read_layout
from app.rag.services import ingest_pipeline


def fast_settings(**changes: Any) -> Settings:
    """Return settings with a short retry wait, so the retry tests do not sleep."""
    return get_settings().model_copy(update={"layout_ingestor_backoff_s": 0.001, **changes})


def block(tag: str, text: str, page: int, level: int = 0) -> dict[str, Any]:
    """One ingestor block: a heading (tag 'header'), paragraph ('para'), or list item."""
    return {"tag": tag, "level": level, "page_idx": page, "sentences": [text], "block_idx": 0}


def table(page: int, rows: int, width: int = 40) -> dict[str, Any]:
    """One ingestor table block with a header row and the given number of body rows."""
    def cells(prefix: str) -> list[dict[str, str]]:
        return [{"cell_value": f"{prefix}{'x' * width}"}, {"cell_value": prefix}]

    return {
        "tag": "table", "level": 0, "page_idx": page, "name": "", "block_idx": 1,
        "table_rows": [{"type": "table_header", "cells": cells("H")}]
        + [{"type": "table_row", "cells": cells(f"r{n}")} for n in range(rows)],
    }


def answer(blocks: list[dict[str, Any]]) -> httpx.Response:
    """The ingestor's JSON answer for a block list."""
    return httpx.Response(200, json={"return_dict": {"result": {"blocks": blocks}}})


def test_read_layout_posts_the_file_and_builds_the_layout_tree() -> None:
    """The file goes to /api/parseDocument; the answer's blocks become llmsherpa's tree."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answer([block("header", "Intro", 0), block("para", "Hello.", 0, level=1)])

    document = read_layout(b"%PDF-1", ".PDF", fast_settings(), httpx.MockTransport(handle))
    assert [chunk.to_text() for chunk in document.chunks()] == ["Hello."]
    assert seen[0].url.path == "/api/parseDocument"
    assert seen[0].url.params["renderFormat"] == "all"
    assert b'filename="original.pdf"' in seen[0].content and b"%PDF-1" in seen[0].content


def test_read_layout_retries_a_busy_ingestor_then_gives_up_with_one_error() -> None:
    """A 503 is retried and can succeed; a 500 that never clears raises LayoutIngestorError."""
    answers = iter([httpx.Response(503), answer([block("para", "ok", 0)])])
    document = read_layout(
        b"x", ".pdf", fast_settings(), httpx.MockTransport(lambda request: next(answers))
    )
    assert len(document.chunks()) == 1
    calls: list[int] = []

    def always_down(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500)

    with pytest.raises(LayoutIngestorError):
        read_layout(b"x", ".pdf", fast_settings(), httpx.MockTransport(always_down))
    assert len(calls) == 3


def test_read_layout_rejects_unreadable_answers_and_lost_connections() -> None:
    """A body without blocks, a 400, and a connection error all raise LayoutIngestorError."""
    def lost(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    for handler in (
        lambda request: httpx.Response(200, json={"status": 200}),
        lambda request: httpx.Response(400),
        lost,
    ):
        with pytest.raises(LayoutIngestorError):
            read_layout(b"x", ".pdf", fast_settings(), httpx.MockTransport(handler))


def chunks_for(blocks: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, **changes: Any):
    """Chunk a block list as build_layout_chunks does, without the network."""
    monkeypatch.setattr(ingest_pipeline, "read_layout", lambda *args: Document(blocks))
    settings = get_settings().model_copy(update=changes)
    return ingest_pipeline.build_layout_chunks("doc-1", b"x", ".pdf", settings)


def test_chunks_join_blocks_under_one_heading_and_page_and_keep_pages_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neighbors under one heading on one page join; a new page or heading starts a chunk."""
    blocks = [
        block("header", "Methods", 0), block("para", "First.", 0, 1),
        block("para", "Second.", 0, 1), block("para", "Third.", 1, 1),
        block("header", "Results", 1), block("para", "Fourth.", 1, 1),
    ]
    pages, chunks = chunks_for(blocks, monkeypatch)
    assert pages == 2
    assert [(c.page, c.headings, c.text) for c in chunks] == [
        (1, "Methods", "First.\n\nSecond."), (2, "Methods", "Third."), (2, "Results", "Fourth."),
    ]
    assert len({c.chunk_id for c in chunks}) == 3


def test_a_long_table_splits_by_rows_with_its_header_on_every_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table is its own chunk; over the limit it is cut by rows and each part has the header."""
    _, chunks = chunks_for([table(0, rows=12)], monkeypatch, layout_chunk_chars=300)
    assert len(chunks) > 1
    assert all(chunk.text.startswith("| H") and "| ---" in chunk.text for chunk in chunks)
    rows = [line for chunk in chunks for line in chunk.text.splitlines() if "r" in line[:8]]
    assert len(rows) == 12


def test_no_blocks_means_no_chunks_so_a_scan_goes_to_document_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan has no text layer: no chunks, one page, and indexing keeps it for OCR."""
    assert chunks_for([], monkeypatch) == (1, [])
    monkeypatch.setattr(ingest_pipeline, "build_layout_chunks", lambda *args: (1, []))
    assert indexing._parsed(b"%PDF-1", ".pdf", "doc-1", get_settings()) == (1, [], "layout")


def test_reader_choice_layout_plain_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """PDF, DOCX, PPTX, HTML use the ingestor; text uses the plain reader; images wait for OCR;
    a failing ingestor falls back to the plain reader."""
    settings = get_settings()
    assert indexing._parsed(b"\x89PNG", ".png", "doc-1", settings) == (0, [], "plain")
    assert indexing._parsed(b"Hello world.", ".txt", "doc-1", settings)[2] == "plain"

    def down(*args: Any) -> None:
        raise LayoutIngestorError("down")

    monkeypatch.setattr(ingest_pipeline, "build_layout_chunks", down)
    monkeypatch.setattr(indexing, "_plain_chunks", lambda *args: (1, []))
    assert indexing._parsed(b"<p>x</p>", ".html", "doc-1", settings) == (1, [], "layout_fallback")
    assert not ingest_pipeline.uses_layout_reader(".md")
    assert layout_reader.PARSE_PATH == "/api/parseDocument"
