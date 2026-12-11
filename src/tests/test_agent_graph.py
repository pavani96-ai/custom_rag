"""Tests for the retrieve -> cite graph over a mocked RAG."""

import json
from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID, passage_json
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.retrieval.factory import build_rag_client
from agents.supervisor.graph import NO_PASSAGES, answer_question, build_graph
from app.config.settings import Settings

COLLECTION = UUID(COLLECTION_ID)


def mock_rag(passages: list[dict[str, object]], seen: list[httpx.Request]) -> httpx.MockTransport:
    """Return a RAG whose /search answers with the given passages."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Record the request and answer it."""
        seen.append(request)
        return httpx.Response(200, json=passages)

    return httpx.MockTransport(handle)


@pytest.mark.anyio
async def test_question_returns_cited_passages(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    """The answer quotes the top passages with citations, under one trace sent to the RAG."""
    seen: list[httpx.Request] = []
    rag = build_rag_client(
        agent_settings, transport=mock_rag([passage_json(n) for n in (1, 2, 3, 4)], seen)
    )
    trace_id, answer = await answer_question(
        build_graph(rag, agent_settings), "What is CRAG?", COLLECTION
    )

    assert [c.marker for c in answer.citations] == [1, 2, 3]
    assert [c.page for c in answer.citations] == [1, 2, 3]
    assert answer.text.startswith("[1] Passage text.")
    assert answer.limited_by is None
    assert seen[0].headers["x-request-id"] == trace_id
    assert json.loads(seen[0].read())["top_k"] == agent_settings.rag_search_top_k
    names = {
        s.name for s in spans.get_finished_spans() if format(s.context.trace_id, "032x") == trace_id
    }
    assert {"question", "node.retrieve", "node.cite", "rag.search"} <= names


@pytest.mark.anyio
async def test_no_passages_says_so(agent_settings: Settings) -> None:
    """With nothing retrieved, the answer says so and cites nothing."""
    rag = build_rag_client(agent_settings, transport=mock_rag([], []))
    _, answer = await answer_question(build_graph(rag, agent_settings), "q", COLLECTION)
    assert answer.text == NO_PASSAGES
    assert answer.citations == []


@pytest.mark.anyio
async def test_step_cap_stops_the_graph(agent_settings: Settings) -> None:
    """With one step allowed, retrieve runs, cite is refused, and the answer names the cap."""
    capped = agent_settings.model_copy(update={"agent_max_steps": 1})
    rag = build_rag_client(capped, transport=mock_rag([passage_json(1)], []))
    _, answer = await answer_question(build_graph(rag, capped), "q", COLLECTION)
    assert answer.limited_by == "steps"
    assert answer.citations == []
