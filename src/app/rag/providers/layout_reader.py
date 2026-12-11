"""Client for the self-hosted layout ingestor (llmsherpa's nlm-ingestor).

The worker posts one file and gets the document's layout blocks back (headings, paragraphs, list
items, tables, with page numbers). llmsherpa's own reader makes this call without a timeout, so the
call is made here with a timeout and retries from settings, and llmsherpa's `Document` builds the
layout tree from the blocks.
"""

from typing import Any

import httpx
from llmsherpa.readers import Document

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.utils.retry import RETRY_STATUS, with_backoff

logger = get_logger(__name__)

PARSE_PATH = "/api/parseDocument"


class LayoutIngestorError(RuntimeError):
    """The ingestor was unreachable, answered with an error, or returned no usable blocks."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Keep the HTTP status so the shared retry helper can tell a passing failure."""
        super().__init__(message)
        self.status_code = status_code


def read_layout(
    data: bytes, suffix: str, settings: Settings, transport: httpx.BaseTransport | None = None
) -> Document:
    """Send the file to the ingestor and return its layout tree. OCR stays off.

    A scan has no text layer, so it comes back empty and indexing sends it to Document AI, the one
    OCR engine (2026-12-07, owner's decision). Raises LayoutIngestorError when the ingestor fails.
    """
    try:
        blocks = with_backoff(
            lambda: _post_file(data, suffix, settings, transport),
            settings.layout_ingestor_attempts, settings.layout_ingestor_backoff_s,
            on_retry=lambda error: logger.warning(
                "layout_ingestor_retry", error_type=type(error).__name__
            ),
        )
    except httpx.HTTPError as error:
        raise LayoutIngestorError(f"Layout ingestor failed: {type(error).__name__}") from error
    return Document(blocks)


def _post_file(
    data: bytes, suffix: str, settings: Settings, transport: httpx.BaseTransport | None
) -> list[dict[str, Any]]:
    """Post the file once and return the block list from the ingestor's JSON answer."""
    url = settings.layout_ingestor_url.rstrip("/") + PARSE_PATH
    with httpx.Client(timeout=settings.layout_ingestor_timeout_s, transport=transport) as client:
        response = client.post(
            url, params={"renderFormat": "all"},
            files={"file": (f"original{suffix.lower()}", data)},
        )
    if response.status_code in RETRY_STATUS or response.status_code >= 400:
        raise LayoutIngestorError(
            f"Layout ingestor answered HTTP {response.status_code}", response.status_code
        )
    return _blocks(response)


def _blocks(response: httpx.Response) -> list[dict[str, Any]]:
    """Return the block list of an ingestor answer, or raise when the answer is malformed."""
    try:
        blocks = response.json()["return_dict"]["result"]["blocks"]
    except (ValueError, KeyError, TypeError) as error:
        raise LayoutIngestorError("Layout ingestor returned an unreadable answer.") from error
    if not isinstance(blocks, list):
        raise LayoutIngestorError("Layout ingestor returned an unreadable answer.")
    return blocks
