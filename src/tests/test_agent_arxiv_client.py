"""Tests for the arXiv client: paging, the update window, throttling, retries, and PDFs."""

import httpx
import pytest
from agent_arxiv_fixtures import entry, feed, utc
from test_agent_rag_client import Recorder

from agents.middleware.retry import RetryPolicy
from agents.middleware.throttle import Throttle
from agents.papers.arxiv.client import ArxivClient

pytestmark = pytest.mark.anyio

API_URL = "http://arxiv.test/api/query"


class FakeClock:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        """Start at time zero with no sleeps."""
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        """Return the current fake time."""
        return self.now

    async def sleep(self, seconds: float) -> None:
        """Advance the fake time instead of waiting."""
        self.sleeps.append(seconds)
        self.now += seconds


def client_for(handler: Recorder, clock: FakeClock, pdf_max_bytes: int = 1000) -> ArxivClient:
    """Build a client over a mock transport, with a 3 s throttle on the fake clock."""
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ArxivClient(
        http,
        api_url=API_URL,
        pdf_base_url="http://arxiv.test/pdf/",
        retry=RetryPolicy(max_attempts=3, initial_seconds=3.0, max_seconds=60.0),
        throttle=Throttle(3.0, clock=clock, sleep=clock.sleep),
        page_size=2,
        pdf_max_bytes=pdf_max_bytes,
        sleep=clock.sleep,
    )


async def test_paging_stops_at_the_first_paper_older_than_the_window() -> None:
    """Page two holds an old paper, so the client stops there and drops it."""
    arxiv = Recorder(
        httpx.Response(200, content=feed(entry("2412.00001", 1, "2026-12-05"),
                                         entry("2412.00002", 1, "2026-12-04"), total=9)),
        httpx.Response(200, content=feed(entry("2412.00003", 3, "2026-12-03"),
                                         entry("2401.00004", 1, "2026-01-01"), total=9)),
    )  # fmt: skip
    papers = await client_for(arxiv, FakeClock()).recent_papers("cs.CL", utc("2026-12-01"), 10)
    assert [p.versioned_id for p in papers] == ["2412.00001v1", "2412.00002v1", "2412.00003v3"]
    assert arxiv.requests[1].url.params["start"] == "2"
    assert len(arxiv.requests) == 2


async def test_calls_are_spaced_three_seconds_apart() -> None:
    """Two pages mean two calls, the second one at least 3 s after the first."""
    page = feed(entry("2412.00001", 1, "2026-12-05"), entry("2412.00002", 1, "2026-12-04"),
                total=4)  # fmt: skip
    arxiv = Recorder(httpx.Response(200, content=page), httpx.Response(200, content=feed()))
    clock = FakeClock()
    await client_for(arxiv, clock).recent_papers("cs.CL", utc("2026-12-01"), 10)
    assert clock.sleeps == [3.0]
