"""Tests for routing chat turns to a table answer or to document chat.

Routers, databases, and models are fakes.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest
from async_fakes import aresult, collect
from fastapi import HTTPException
from route_patches import patch_routes

from app.api import answer_pipeline, auth, question_router, routes
from app.rag.prompts import prompts
from app.schema import models
from app.utils.chat_stream import ChatStatus, text_stream

pytestmark = pytest.mark.anyio


def _table_decision() -> SimpleNamespace:
    """Build a router decision that names one table."""
    return models.RouteDecision(route="sql", dataset_number=1, reason="test", multihop=False)


# Patched helpers that the code awaits, so a plain stand-in is wrapped to be awaitable.


# Patched helpers that the code awaits, so a plain stand-in is wrapped to be awaitable.
ASYNC_PATCHES = {
    "answer_table", "_plan", "load_document_texts", "stream_summary", "summary_focus",
    "generic_summary", "answer_documents",
}


async def _route_chat(monkeypatch, decision, **patches) -> question_router.RoutedChat | None:
    """Run routed_chat_answer with the given router decision and patched helpers."""
    patch_routes(monkeypatch, "list_datasets", aresult(lambda conn, cid: [object()]))
    patch_routes(monkeypatch, "ready_documents", aresult(lambda conn, cid: []))
    patch_routes(monkeypatch, "_decide", aresult(lambda s, q, d, docs: decision))
    for name, value in patches.items():
        patch_routes(monkeypatch, name, aresult(value) if name in ASYNC_PATCHES else value)
    settings = Mock(plan_max_parallel_steps=2)
    return await question_router.routed_chat_answer(Mock(), Mock(), uuid4(), "Question?", settings)


def chat_settings() -> Mock:
    """Settings for a chat request."""
    return Mock()


def _patch_turn(monkeypatch, conversation_id=None) -> dict:
    """Patch the conversation open and the save; return the dict that collects the save."""
    saved: dict = {}
    patch_routes(monkeypatch, "_open_turn", aresult(
        lambda *args: (conversation_id or uuid4(), [], "")
    )
    )

    async def fake_persist(settings, cid, question, answer, citations) -> str:
        saved.update(question=question, answer=answer, citations=citations)
        return "message-1"

    patch_routes(monkeypatch, "persist_turn", fake_persist)
    return saved


async def test_routed_chat_answer_yields_table_answer(monkeypatch) -> None:
    """A sql decision yields the table answer as one delta."""
    answer = models.Answer(answer="12 Europe pending", sources=[], retrieved_contexts=None)
    result = await _route_chat(monkeypatch, _table_decision(), answer_table=lambda *args: answer)
    assert result.route == "sql"
    assert await collect(result.deltas) == ["12 Europe pending"]


def _no_database(monkeypatch) -> None:
    """Make the stream's own database connection a fake."""

    @asynccontextmanager
    async def fake_connection(*args, **kwargs):
        """Yield a stand-in connection."""
        yield MagicMock()

    patch_routes(monkeypatch, "connect_async_db", fake_connection)


def _no_documents(*args) -> models.Answer:
    """Document search must not run for a table question."""
    raise AssertionError("document search ran")


async def test_failed_plan_raises_inside_the_stream_without_document_search(monkeypatch) -> None:
    """When planning fails, the multistep stream raises a 502; documents are not searched."""
    decision = models.RouteDecision(route="multistep", dataset_number=None, multihop=False)
    _no_database(monkeypatch)
    result = await _route_chat(
        monkeypatch, decision, _plan=lambda *args: None, answer_documents=_no_documents,
    )
    deltas = result.deltas
    assert await anext(deltas) == ChatStatus("Planning the steps")
    with pytest.raises(HTTPException) as caught:
        await anext(deltas)
    assert caught.value.status_code == 502


def _failing_summary(*args) -> str:
    """A summary model call that fails."""
    raise TimeoutError("summary timed out")


@pytest.mark.parametrize("generic", [True, False])
async def test_failed_chat_summary_streams_a_502_not_the_document_path(
    monkeypatch, generic
) -> None:
    """A failed generic or focused summary call becomes a 502 inside the stream."""
    decision = models.RouteDecision(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf", title="")
    patch_routes(monkeypatch, "document_for", lambda d, docs: document)
    result = await _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: ["part 1"],
        summary_focus=lambda settings, question, name: "generic" if generic else "focused",
        generic_summary=_failing_summary, stream_summary=_failing_summary,
        answer_documents=_no_documents,
    )
    assert result is not None and result.route == "summary"
    with pytest.raises(HTTPException) as caught:
        await collect(result.deltas)
    assert caught.value.status_code == 502
    assert "policy.pdf" in caught.value.detail and "TimeoutError" in caught.value.detail


async def test_a_routed_502_becomes_an_error_event_and_no_saved_turn(monkeypatch) -> None:
    """A failed table query or plan is sent as an error event with its detail."""
    saved = _patch_turn(monkeypatch, uuid4())

    async def failing():
        raise HTTPException(status_code=502, detail="Planning the steps failed.")
        yield ""

    body = SimpleNamespace(query="How many?", conversation_id=None)
    events = await collect(
        await answer_pipeline.routed_chat_events(
            Mock(), uuid4(), "ws", body, Mock(), uuid4(), failing()
        )
    )
    assert events[-1] == 'event: error\ndata: {"detail": "Planning the steps failed."}\n\n'
    assert saved == {}


async def test_routed_chat_events_streams_and_saves_turn(monkeypatch) -> None:
    """A routed answer streams as one delta and is saved with no citations."""
    conversation_id = uuid4()
    saved = _patch_turn(monkeypatch, conversation_id)
    body = SimpleNamespace(query="How many Europe pending?", conversation_id=None)
    events = await collect(
        await answer_pipeline.routed_chat_events(
            Mock(), uuid4(), "ws", body, Mock(), uuid4(), text_stream("12 Europe pending")
        )
    )
    assert len(events) == 3
    assert "conversation" in events[0]
    assert "12 Europe pending" in events[1]
    assert "message-1" in events[2]
    assert saved == {
        "question": "How many Europe pending?", "answer": "12 Europe pending", "citations": [],
    }


def _patch_chat_stream(monkeypatch, rewritten: str = "How many?") -> SimpleNamespace:
    """Patch the collection check, turn opening, and rewrite; return the opened turn."""
    turn = SimpleNamespace(conversation_id=uuid4(), history=[], summary="")
    monkeypatch.setattr(auth, "authorize_collection", aresult(lambda *args, **kwargs: "ws"))
    monkeypatch.setattr(answer_pipeline, "open_chat_turn", aresult(lambda *args: turn))
    monkeypatch.setattr(question_router, "collection_catalog", aresult(lambda *args: ""))
    monkeypatch.setattr(routes, "rewrite_question", aresult(lambda *args: rewritten))
    return turn


async def test_chat_stream_uses_document_path_otherwise(monkeypatch) -> None:
    """Without a routed answer, the chat route uses document chat as before."""
    routed_events = AsyncMock(return_value=text_stream())
    document_events = AsyncMock(return_value=text_stream())
    _patch_chat_stream(monkeypatch)
    monkeypatch.setattr(question_router, "routed_chat_answer", aresult(lambda *args: None))
    monkeypatch.setattr(answer_pipeline, "routed_chat_events", routed_events)
    monkeypatch.setattr(answer_pipeline, "chat_events", document_events)
    body = SimpleNamespace(query="Why?", conversation_id=None)
    await routes.chat_stream(uuid4(), body, Mock(), Mock(), chat_settings(), uuid4())
    document_events.assert_called_once()
    routed_events.assert_not_called()


def _off_topic_decision() -> models.RouteDecision:
    """Build a router decision that the question is about nothing in the collection."""
    return models.RouteDecision(route="off_topic", confidence=0.9, reason="test")


async def _no_search(*args, **kwargs):
    """Fail the test if a search, summary, or table answer runs."""
    raise AssertionError("an off-topic question must not be searched or answered")


async def test_chat_off_topic_is_refused_with_no_search(monkeypatch) -> None:
    """Chat: an off_topic decision streams the fixed refusal and runs no pipeline."""
    result = await _route_chat(
        monkeypatch, _off_topic_decision(), answer_documents=_no_search,
        answer_table=_no_search, stream_summary=_no_search, stream_multistep=_no_search,
    )
    assert result.route == "off_topic"
    assert await collect(result.deltas) == [prompts.OFF_TOPIC_REPLY]
