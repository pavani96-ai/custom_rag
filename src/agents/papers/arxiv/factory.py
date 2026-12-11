"""Builds the arXiv client from settings."""

import httpx

from agents.middleware.retry import RetryPolicy
from agents.middleware.throttle import Throttle
from agents.papers.arxiv.client import ArxivClient
from app.config.settings import Settings


def build_arxiv_client(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> ArxivClient:
    """Return an arXiv client with timeouts, retries, and the 3-second throttle.

    transport replaces the network layer; tests pass a mock.
    """
    timeout = httpx.Timeout(
        settings.arxiv_read_timeout_seconds, connect=settings.arxiv_connect_timeout_seconds
    )
    http = httpx.AsyncClient(timeout=timeout, transport=transport, follow_redirects=True)
    retry = RetryPolicy(
        max_attempts=settings.arxiv_max_attempts,
        initial_seconds=settings.arxiv_backoff_initial_seconds,
        max_seconds=settings.arxiv_backoff_max_seconds,
    )
    return ArxivClient(
        http,
        api_url=str(settings.arxiv_api_url),
        pdf_base_url=str(settings.arxiv_pdf_base_url),
        retry=retry,
        throttle=Throttle(settings.arxiv_min_interval_seconds),
        page_size=settings.arxiv_page_size,
        pdf_max_bytes=settings.arxiv_pdf_max_bytes,
    )
