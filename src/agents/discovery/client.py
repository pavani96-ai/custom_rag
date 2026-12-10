"""Async client for the arXiv API and PDF downloads (.claude/rules/reliability.md: one per 3 s).

Every attempt, retries included, waits for the shared throttle. Calls have timeouts (set by
the factory), 429/503 and transport errors are retried with backoff, and PDFs are streamed
with a size cap. Logs carry operation, status, and timings only.
"""

import asyncio
import functools
import time
from datetime import datetime

import httpx
import structlog
from opentelemetry import trace

from agents.discovery.feed import ArxivError, FeedPage, parse_feed
from agents.discovery.models import ArxivPaper
from agents.middleware.retry import RetryPolicy, Send, Sleep, send_with_retries
from agents.middleware.throttle import Throttle

PDF_MAGIC = b"%PDF-"

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class ArxivClient:
    """Lists recently updated papers in a category and downloads their PDFs."""

    def __init__(
        self, http: httpx.AsyncClient, *, api_url: str, pdf_base_url: str, retry: RetryPolicy,
        throttle: Throttle, page_size: int, pdf_max_bytes: int, sleep: Sleep = asyncio.sleep,
    ) -> None:
        """Keep the transport pieces; the factory builds them, tests pass fakes."""
        self._http = http
        self._api_url = api_url
        self._pdf_base_url = pdf_base_url
        self._retry = retry
        self._throttle = throttle
        self._page_size = page_size
        self._pdf_max_bytes = pdf_max_bytes
        self._sleep = sleep

    async def recent_papers(self, category: str, since: datetime, limit: int) -> list[ArxivPaper]:
        """Return up to limit papers in the category updated at or after since, newest first.

        A new version of an older paper counts as updated, so new versions are found too.
        """
        papers: list[ArxivPaper] = []
        start = 0
        while len(papers) < limit:
            page = await self._page(category, start)
            fresh = [paper for paper in page.papers if paper.updated >= since]
            papers.extend(fresh)
            start += page.entries
            if _is_last_page(page, fresh, start):
                break
        return papers[:limit]

    async def download_pdf(self, paper: ArxivPaper) -> bytes:
        """Return the paper's PDF bytes, or raise ArxivError (missing, too large, not a PDF)."""
        url = f"{self._pdf_base_url}{paper.versioned_id}"
        with tracer.start_as_current_span("arxiv.pdf") as span:
            started = time.perf_counter()
            response = await self._send("pdf", functools.partial(self._stream, url))
            span.set_attribute("http.response.status_code", response.status_code)
            content = await self._read_capped(response)
            span.set_attribute("arxiv.pdf_bytes", len(content))
        _log_call("pdf", response.status_code, started)
        if not content.startswith(PDF_MAGIC):
            raise ArxivError("arXiv pdf download did not return a PDF")
        return content

    async def aclose(self) -> None:
        """Close the HTTP connection pool."""
        await self._http.aclose()

    async def _page(self, category: str, start: int) -> FeedPage:
        """Fetch and parse one page of the category's papers, newest update first."""
        params = {
            "search_query": f"cat:{category}",
            "sortBy": "lastUpdatedDate",
            "sortOrder": "descending",
            "start": str(start),
            "max_results": str(self._page_size),
        }
        get = functools.partial(self._http.get, self._api_url, params=params)
        with tracer.start_as_current_span("arxiv.query") as span:
            started = time.perf_counter()
            response = await self._send("query", get)
            span.set_attribute("http.response.status_code", response.status_code)
        _log_call("query", response.status_code, started)
        _raise_for_status("query", response)
        page = parse_feed(response.content)
        if page.skipped:
            logger.warning("arxiv_entries_skipped", skipped=page.skipped, entries=page.entries)
        return page

    async def _send(self, operation: str, request: Send) -> httpx.Response:
        """Send a GET through the throttle with retries; raise ArxivError on transport failure."""

        async def throttled() -> httpx.Response:
            """Wait for the throttle, then send one attempt."""
            await self._throttle.wait()
            return await request()

        try:
            return await send_with_retries(
                throttled,
                self._retry,
                self._sleep,
                idempotent=True,
                service="arxiv",
                operation=operation,
            )
        except httpx.TransportError as error:
            raise ArxivError(_transport_message(operation, error)) from error

    async def _stream(self, url: str) -> httpx.Response:
        """Start a streamed GET, so the body can be read with a size cap."""
        request = self._http.build_request("GET", url)
        return await self._http.send(request, stream=True)

    async def _read_capped(self, response: httpx.Response) -> bytes:
        """Read a streamed body, stopping with ArxivError once it passes the size cap."""
        try:
            _raise_for_status("pdf", response)
            if int(response.headers.get("content-length", "0") or 0) > self._pdf_max_bytes:
                raise ArxivError("arXiv pdf is larger than ARXIV_PDF_MAX_BYTES")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > self._pdf_max_bytes:
                    raise ArxivError("arXiv pdf is larger than ARXIV_PDF_MAX_BYTES")
            return bytes(body)
        finally:
            await response.aclose()


def _is_last_page(page: FeedPage, fresh: list[ArxivPaper], next_start: int) -> bool:
    """Stop at an empty page, at the first paper older than the window, or past the total."""
    reached_older = len(fresh) < len(page.papers)
    return page.entries == 0 or reached_older or next_start >= page.total_results


def _raise_for_status(operation: str, response: httpx.Response) -> None:
    """Raise ArxivError for an error status, naming the operation and status only."""
    if response.is_error:
        raise ArxivError(f"arXiv {operation} failed: {response.status_code}")


def _log_call(operation: str, status: int, started: float) -> None:
    """Log one finished call with its status and duration."""
    duration_ms = round((time.perf_counter() - started) * 1000, 1)
    logger.info("arxiv_call", operation=operation, status=status, duration_ms=duration_ms)


def _transport_message(operation: str, error: httpx.TransportError) -> str:
    """Describe a transport failure without the request's content."""
    if isinstance(error, httpx.TimeoutException):
        return f"arXiv {operation} timed out"
    return f"arXiv {operation} unreachable ({type(error).__name__})"
