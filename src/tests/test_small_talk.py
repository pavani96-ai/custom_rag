"""Small talk: a greeting, thanks, or goodbye gets a polite fixed reply with no model call."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.api import routes
from app.guardrails.refusals import answer_outcome
from app.rag.prompts.prompts import SMALL_TALK_REPLIES
from app.rag.routing.classifier import small_talk_reply


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("hi", "greeting"),
        ("Hello!", "greeting"),
        ("  hey   there ", "greeting"),
        ("Good morning.", "greeting"),
        ("hi, how are you?", "greeting"),
        ("Thanks!", "thanks"),
        ("ok thank you so much", "thanks"),
        ("bye", "goodbye"),
        ("See you!", "goodbye"),
    ],
)
def test_small_talk_gets_its_polite_reply(message: str, kind: str) -> None:
    """A whole message of small talk, in any case or spacing, maps to its reply."""
    assert small_talk_reply(message) == SMALL_TALK_REPLIES[kind]


@pytest.mark.parametrize(
    "message",
    [
        "hi, what is RAG?",
        "Hello, summarize raptor_2024.pdf",
        "thanks, and what about 2025?",
        "Which hike starts at Hilltop?",
        "history of the company",
        "",
    ],
)
def test_a_question_is_not_small_talk(message: str) -> None:
    """Anything beyond small talk goes to the router as a question."""
    assert small_talk_reply(message) is None


def test_small_talk_replies_are_counted_as_small_talk() -> None:
    """The outcome counter labels every polite reply small_talk, not answered."""
    assert {answer_outcome(reply) for reply in SMALL_TALK_REPLIES.values()} == {"small_talk"}


def _model_calls_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every model-backed step fail the test if it runs."""
    for name in ("start_question_check", "rewrite_question", "collection_catalog",
                 "answer_routed", "routed_chat_answer"):
        monkeypatch.setattr(routes, name, Mock(side_effect=AssertionError(name)))


def test_ask_greeting_is_answered_without_rail_rewrite_or_router(monkeypatch) -> None:
    """/ask: "hi" returns the greeting reply, labeled small_talk, with no sources."""
    _model_calls_fail(monkeypatch)
    monkeypatch.setattr(routes, "authorize_collection", lambda *args, **kwargs: "ws")
    body = SimpleNamespace(query="hi", conversation_id=None)
    answer = routes.ask_collection(uuid4(), body, Mock(), Mock(), settings=Mock(),
                                   user_id=uuid4())
    assert (answer.route, answer.answer) == ("small_talk", SMALL_TALK_REPLIES["greeting"])
    assert answer.sources == []


def test_chat_greeting_streams_the_reply_and_saves_the_turn(monkeypatch) -> None:
    """Chat: "hi" goes through the routed path as small_talk, with no model call."""
    _model_calls_fail(monkeypatch)
    turn = SimpleNamespace(conversation_id=uuid4(), history=[], summary="")
    monkeypatch.setattr(routes, "authorize_collection", lambda *args, **kwargs: "ws")
    monkeypatch.setattr(routes, "open_chat_turn", lambda *args: turn)
    routed_events = Mock(return_value=iter([]))
    monkeypatch.setattr(routes, "routed_chat_events", routed_events)
    monkeypatch.setattr(routes, "chat_events", Mock(side_effect=AssertionError("documents")))
    body = SimpleNamespace(query="Hello!", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), Mock(), uuid4())
    deltas = routed_events.call_args.args[6]
    assert routed_events.call_args.kwargs["route"] == "small_talk"
    assert list(deltas) == [SMALL_TALK_REPLIES["greeting"]]
