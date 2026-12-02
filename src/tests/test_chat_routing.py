"""Tests for routing chat turns to a table answer. Routers, databases, and models are fakes."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from app.api import answer_pipeline, question_router, routes


def _table_decision() -> SimpleNamespace:
    """Build a router decision that names one table."""
    return SimpleNamespace(route="table", dataset_number=1, sub_questions=[], reason="test")


def test_routed_table_answer_returns_text_for_table_route(monkeypatch) -> None:
    """A table decision returns the table answer text."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: [])
    monkeypatch.setattr(question_router, "_decide", lambda s, q, d: _table_decision())
    monkeypatch.setattr(
        question_router,
        "_answer_table",
        lambda *args: SimpleNamespace(answer="12 Europe pending"),
    )
    text = question_router.routed_table_answer(Mock(), Mock(), uuid4(), "How many?")
    assert text == "12 Europe pending"


def test_routed_table_answer_returns_none_for_documents_route(monkeypatch) -> None:
    """A documents decision leaves the question to the document path."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: [])
    monkeypatch.setattr(
        question_router,
        "_decide",
        lambda s, q, d: SimpleNamespace(route="documents", sub_questions=[]),
    )
    assert question_router.routed_table_answer(Mock(), Mock(), uuid4(), "Why?") is None


def test_routed_table_answer_returns_none_when_table_fails(monkeypatch) -> None:
    """If the table query fails, the caller falls back to documents."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: [])
    monkeypatch.setattr(question_router, "_decide", lambda s, q, d: _table_decision())
    monkeypatch.setattr(question_router, "_answer_table", lambda *args: None)
    assert question_router.routed_table_answer(Mock(), Mock(), uuid4(), "How many?") is None


def test_table_chat_opens_turn_before_streaming(monkeypatch) -> None:
    """The conversation is opened when the events are built, not when they are streamed.

    The route's database connection closes after the route returns, so a lazy open fails.
    """
    opened = []

    def fake_open(*args) -> tuple:
        opened.append(True)
        return uuid4(), [], ""

    monkeypatch.setattr(answer_pipeline, "_open_turn", fake_open)
    body = SimpleNamespace(query="How many?", conversation_id=None)
    answer_pipeline.table_chat_events(Mock(), uuid4(), "ws", body, Mock(), uuid4(), "12")
    assert opened == [True]


def test_table_chat_events_streams_and_saves_turn(monkeypatch) -> None:
    """A table answer streams as one delta and is saved with no citations."""
    conversation_id = uuid4()
    saved: dict = {}
    monkeypatch.setattr(answer_pipeline, "_open_turn", lambda *args: (conversation_id, [], ""))

    def fake_persist(settings, cid, question, answer, citations) -> str:
        saved.update(question=question, answer=answer, citations=citations)
        return "message-1"

    monkeypatch.setattr(answer_pipeline, "persist_turn", fake_persist)
    body = SimpleNamespace(query="How many Europe pending?", conversation_id=None)
    events = list(
        answer_pipeline.table_chat_events(
            Mock(), uuid4(), "ws", body, Mock(), uuid4(), "12 Europe pending"
        )
    )
    assert len(events) == 3
    assert "conversation" in events[0]
    assert "12 Europe pending" in events[1]
    assert "message-1" in events[2]
    assert saved == {
        "question": "How many Europe pending?",
        "answer": "12 Europe pending",
        "citations": [],
    }


def test_chat_stream_uses_table_path_when_router_picks_table(monkeypatch) -> None:
    """The chat route streams the table path and skips document chat."""
    table_events = Mock(return_value=iter([]))
    document_events = Mock(return_value=iter([]))
    monkeypatch.setattr(routes, "authorize_collection", lambda *args, **kwargs: "ws")
    monkeypatch.setattr(routes, "routed_table_answer", lambda *args: "12")
    monkeypatch.setattr(routes, "table_chat_events", table_events)
    monkeypatch.setattr(routes, "chat_events", document_events)
    body = SimpleNamespace(query="How many?", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), Mock(), uuid4())
    table_events.assert_called_once()
    document_events.assert_not_called()


def test_chat_stream_uses_document_path_otherwise(monkeypatch) -> None:
    """Without a table answer, the chat route uses document chat as before."""
    table_events = Mock(return_value=iter([]))
    document_events = Mock(return_value=iter([]))
    monkeypatch.setattr(routes, "authorize_collection", lambda *args, **kwargs: "ws")
    monkeypatch.setattr(routes, "routed_table_answer", lambda *args: None)
    monkeypatch.setattr(routes, "table_chat_events", table_events)
    monkeypatch.setattr(routes, "chat_events", document_events)
    body = SimpleNamespace(query="Why?", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), Mock(), uuid4())
    document_events.assert_called_once()
    table_events.assert_not_called()
