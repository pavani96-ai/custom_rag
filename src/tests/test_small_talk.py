"""Small talk: a greeting, thanks, or goodbye gets a polite fixed reply with no model call."""


import pytest

from app.rag.prompts.prompts import SMALL_TALK_REPLIES
from app.rag.routing.classifier import small_talk_reply

pytestmark = pytest.mark.anyio


SMALL_TALK_GETS_ITS_POLITE_REPLY_CASES = [
        ("hi", "greeting"),
        ("Hello!", "greeting"),
        ("  hey   there ", "greeting"),
        ("Good morning.", "greeting"),
        ("hi, how are you?", "greeting"),
        ("Thanks!", "thanks"),
        ("ok thank you so much", "thanks"),
        ("bye", "goodbye"),
        ("See you!", "goodbye"),
    ]


def test_small_talk_gets_its_polite_reply() -> None:
    """A whole message of small talk, in any case or spacing, maps to its reply."""
    for message, kind in SMALL_TALK_GETS_ITS_POLITE_REPLY_CASES:
        assert small_talk_reply(message) == SMALL_TALK_REPLIES[kind]


A_QUESTION_IS_NOT_SMALL_TALK_CASES = [
        "hi, what is RAG?",
        "Hello, summarize raptor_2024.pdf",
        "thanks, and what about 2025?",
        "Which hike starts at Hilltop?",
        "history of the company",
        "",
    ]


def test_a_question_is_not_small_talk() -> None:
    """Anything beyond small talk goes to the router as a question."""
    for message in A_QUESTION_IS_NOT_SMALL_TALK_CASES:
        assert small_talk_reply(message) is None
