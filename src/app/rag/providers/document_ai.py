"""Google Document AI OCR, the only OCR: scanned or handwritten PDFs and images."""

from google.api_core.client_options import ClientOptions
from google.cloud import documentai

from app.config.settings import Settings

OCR_MIME_TYPES = {
    ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
}


def ocr_pages(data: bytes, settings: Settings, mime_type: str) -> list[str]:
    """Send a PDF or image to the Document OCR processor and return each page's text, in order.

    Credentials come from Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS).
    """
    client = _client(settings.document_ai_location)
    name = client.processor_path(
        settings.google_cloud_project, settings.document_ai_location,
        settings.document_ai_processor_id,
    )
    raw = documentai.RawDocument(content=data, mime_type=mime_type)
    request = documentai.ProcessRequest(name=name, raw_document=raw)
    response = client.process_document(request=request)
    return page_texts(response.document)


def page_texts(document: documentai.Document) -> list[str]:
    """Return the text of each page of a Document AI result, in page order."""
    return [_anchor_text(document.text, page.layout.text_anchor) for page in document.pages]


def _anchor_text(full_text: str, anchor: documentai.Document.TextAnchor) -> str:
    """Join the text segments that one page or block points to in the full document text."""
    return "".join(
        full_text[int(segment.start_index) : int(segment.end_index)]
        for segment in anchor.text_segments
    )


def _client(location: str) -> documentai.DocumentProcessorServiceClient:
    """Return a Document AI client pointed at the regional endpoint for this location."""
    options = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
    return documentai.DocumentProcessorServiceClient(client_options=options)
