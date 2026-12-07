"""Tests for the Document AI OCR provider. The Google client is replaced by a mock."""

from unittest.mock import MagicMock

import pytest
from google.cloud import documentai

from app.config.settings import get_settings
from app.rag.providers import document_ai


def two_page_document() -> documentai.Document:
    """Return a Document AI result whose two pages point at separate slices of the text."""
    anchor_one = documentai.Document.TextAnchor(
        text_segments=[documentai.Document.TextAnchor.TextSegment(start_index=0, end_index=9)]
    )
    anchor_two = documentai.Document.TextAnchor(
        text_segments=[documentai.Document.TextAnchor.TextSegment(start_index=9, end_index=18)]
    )
    return documentai.Document(
        text="Page one.Page two.",
        pages=[
            documentai.Document.Page(
                layout=documentai.Document.Page.Layout(text_anchor=anchor_one)
            ),
            documentai.Document.Page(
                layout=documentai.Document.Page.Layout(text_anchor=anchor_two)
            ),
        ],
    )


def test_page_texts_returns_each_page_in_order() -> None:
    """Each page's text comes from its own text anchor, in page order."""
    assert document_ai.page_texts(two_page_document()) == ["Page one.", "Page two."]


def test_ocr_pages_sends_one_pdf_request_and_returns_page_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PDF is sent once to the configured processor, and the page texts come back."""
    client = MagicMock()
    client.processor_path.return_value = "projects/p/locations/us/processors/proc-1"
    client.process_document.return_value = MagicMock(document=two_page_document())
    monkeypatch.setattr(document_ai, "_client", lambda location: client)
    settings = get_settings().model_copy(
        update={
            "google_cloud_project": "p", "document_ai_location": "us",
            "document_ai_processor_id": "proc-1",
        }
    )

    pages = document_ai.ocr_pages(b"%PDF-fake", settings, "application/pdf")

    assert pages == ["Page one.", "Page two."]
    client.processor_path.assert_called_once_with("p", "us", "proc-1")
    assert client.process_document.call_count == 1
    request = client.process_document.call_args.kwargs["request"]
    assert request.name == "projects/p/locations/us/processors/proc-1"
    assert request.raw_document.mime_type == "application/pdf"
    assert request.raw_document.content == b"%PDF-fake"
