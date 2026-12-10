"""Tests for rewriting follow-ups before routing, and for /ask history. No provider calls."""

import json

import pytest

from app.config.settings import Settings
from app.rag.routing import rewriter
from app.schema.models import DatasetSummary, DocumentSummary

pytestmark = pytest.mark.anyio

SETTINGS = Settings()

CATALOG = rewriter.catalog_text(
    SETTINGS,
    [
        DatasetSummary(
            table_name="d_secret", sheet_name="Sheet1", filename="retail.csv",
            columns=["region", "revenue"],
        )
    ],
    [DocumentSummary(document_id="doc-secret", filename="policy.pdf")],
)

HISTORY = [
    {"role": "user", "content": "How many staff members work at store S03?"},
    {"role": "assistant", "content": "6 staff members work at S03."},
]


def _fake_model(monkeypatch, reply: str) -> list[str]:
    """Replace the rewrite call with a fixed reply; return the list of payloads it was sent."""
    sent: list[str] = []

    async def ask(settings: Settings, payload: str) -> str:
        """Record the payload and return the fixed reply."""
        sent.append(payload)
        return reply

    monkeypatch.setattr(rewriter, "_ask_model", ask)
    return sent


async def test_first_question_goes_as_is_with_no_call(monkeypatch) -> None:
    """A first question is searched as it is: no model call, even with a catalog."""
    sent = _fake_model(monkeypatch, "anything")
    assert await rewriter.rewrite_question(Settings(), "And tents?", []) == "And tents?"
    first = await rewriter.rewrite_question(Settings(), "Which region is best?", [], "", CATALOG)
    assert first == "Which region is best?"
    assert sent == []


async def test_follow_up_is_rewritten_from_the_history(monkeypatch) -> None:
    """A follow-up gets the model's standalone question, and the model sees the history."""
    sent = _fake_model(monkeypatch, ' "What is the average hourly rate of staff at S03?"\n')
    question = await rewriter.rewrite_question(Settings(), "What is their average rate?", HISTORY)
    assert question == "What is the average hourly rate of staff at S03?"
    payload = json.loads(sent[0])
    assert payload["question"] == "What is their average rate?"
    assert payload["earlier_messages"] == HISTORY


async def test_a_failed_rewrite_keeps_the_question(monkeypatch) -> None:
    """A model error never fails the turn: the question is used as it is."""

    async def broken(settings: Settings, payload: str) -> str:
        """Fail like a provider outage."""
        raise RuntimeError("model down")

    monkeypatch.setattr(rewriter, "_ask_model", broken)
    assert await rewriter.rewrite_question(Settings(), "And tents?", HISTORY) == "And tents?"
