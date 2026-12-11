"""Tests for the RAG client: headers, retries, timeouts, errors, and response validation."""

from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID, Handler, passage_json

from agents.exceptions import RagError
from agents.retrieval.auth import NoToken, TokenProvider
from agents.retrieval.client import RagClient
from agents.retrieval.factory import retry_policy
from app.config.settings import Settings

pytestmark = pytest.mark.anyio
COLLECTION = UUID(COLLECTION_ID)
REQUEST_ID = "0123456789abcdef0123456789abcdef"


class Recorder:
    """A mock RAG: answers each request from a list of responses and records the requests."""

    def __init__(self, *outcomes: httpx.Response | Exception) -> None:
        """Keep the responses (or errors) to return, in order."""
        self.outcomes = list(outcomes)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request and return (or raise) the next outcome."""
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client_for(
    handler: Handler, agent_settings: Settings, sleeps: list[float],
    tokens: TokenProvider | None = None,
) -> RagClient:
    """Build a client over a mock transport whose sleeps are recorded, not waited."""

    async def record_sleep(seconds: float) -> None:
        """Record the wait instead of sleeping."""
        sleeps.append(seconds)

    http = httpx.AsyncClient(base_url="http://rag.test", transport=httpx.MockTransport(handler))
    return RagClient(http, retry_policy(agent_settings), tokens or NoToken(), sleep=record_sleep)


async def test_search_returns_validated_passages(agent_settings: Settings) -> None:
    """A 200 body becomes typed passages, and the query and top_k are sent."""
    rag = Recorder(httpx.Response(200, json=[passage_json(1), passage_json(2)]))
    passages = await client_for(rag, agent_settings, []).search(COLLECTION, "q", 5, REQUEST_ID)
    assert [p.page for p in passages] == [1, 2]
    sent = rag.requests[0]
    assert sent.url.path == f"/collections/{COLLECTION_ID}/search"
    assert sent.read() == b'{"query":"q","top_k":5,"multihop":false}'


async def test_a_multihop_search_sends_the_flag(agent_settings: Settings) -> None:
    """multihop=True reaches the RAG, which then searches the question's parts."""
    rag = Recorder(httpx.Response(200, json=[passage_json(1)]))
    await client_for(rag, agent_settings, []).search(COLLECTION, "q", 5, REQUEST_ID, True)
    assert rag.requests[0].read() == b'{"query":"q","top_k":5,"multihop":true}'


async def test_429_is_retried_after_retry_after(agent_settings: Settings) -> None:
    """A 429 waits for Retry-After, then the next attempt succeeds."""
    rag = Recorder(
        httpx.Response(429, headers={"Retry-After": "2"}),
        httpx.Response(200, json=[passage_json(1)]),
    )
    sleeps: list[float] = []
    passages = await client_for(rag, agent_settings, sleeps).search(COLLECTION, "q", 5, REQUEST_ID)
    assert len(passages) == 1
    assert sleeps == [2.0]


async def test_ask_timeout_is_not_retried(agent_settings: Settings) -> None:
    """/ask may have run the RAG's model, so a read timeout fails at once."""
    rag = Recorder(httpx.ReadTimeout("slow"))
    with pytest.raises(RagError, match="timed out"):
        await client_for(rag, agent_settings, []).ask(COLLECTION, "q", REQUEST_ID)
    assert len(rag.requests) == 1
