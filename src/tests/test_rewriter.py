"""Tests for rewriting follow-ups before routing, and for /ask history. No provider calls."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api import answer_pipeline, routes
from app.config.settings import Settings
from app.rag.routing import rewriter
from app.schema.models import Answer, AskIn, DatasetSummary, DocumentSummary

HISTORY = [
    {"role": "user", "content": "How many staff members work at store S03?"},
    {"role": "assistant", "content": "6 staff members work at S03."},
]


def _fake_model(monkeypatch, reply: str) -> list[str]:
    """Replace the rewrite call with a fixed reply; return the list of payloads it was sent."""
    sent: list[str] = []

    def ask(settings: Settings, payload: str) -> str:
        """Record the payload and return the fixed reply."""
        sent.append(payload)
        return reply

    monkeypatch.setattr(rewriter, "_ask_model", ask)
    return sent


CATALOG = rewriter.catalog_text(
    [
        DatasetSummary(
            table_name="d_secret",
            sheet_name="Sheet1",
            filename="retail.csv",
            columns=["region", "revenue"],
        )
    ],
    [DocumentSummary(document_id="doc-secret", filename="policy.pdf")],
)


def test_nothing_to_rewrite_from_makes_no_call(monkeypatch) -> None:
    """With no earlier messages, no summary, and no catalog, the model is not called."""
    sent = _fake_model(monkeypatch, "anything")
    assert rewriter.rewrite_question(Settings(), "And tents?", []) == "And tents?"
    assert sent == []


def test_first_question_is_rewritten_with_the_catalog(monkeypatch) -> None:
    """A vague first question is rewritten in one call that sees the tables and documents."""
    sent = _fake_model(monkeypatch, "Which region has the highest total revenue?")
    question = rewriter.rewrite_question(Settings(), "Which region is best?", [], "", CATALOG)
    assert question == "Which region has the highest total revenue?"
    assert len(sent) == 1
    contents = json.loads(sent[0])["collection_contents"]
    assert "retail.csv (Sheet1): region, revenue" in contents
    assert "document: policy.pdf" in contents


def test_catalog_has_no_internal_ids() -> None:
    """Table names and document IDs stay out of model text."""
    assert "d_secret" not in CATALOG
    assert "doc-secret" not in CATALOG


def test_catalog_cuts_long_column_lists() -> None:
    """A very wide table shows at most the column character limit."""
    wide = DatasetSummary(
        table_name="d_w", sheet_name="S", filename="w.csv", columns=[f"col{n}" for n in range(500)]
    )
    line = rewriter.catalog_text([wide], [])
    assert len(line) <= len("table: w.csv (S): ") + rewriter.MAX_CATALOG_COLUMN_CHARS


def test_old_name_still_rewrites(monkeypatch) -> None:
    """rewrite_follow_up is the same function under its earlier name."""
    assert rewriter.rewrite_follow_up is rewriter.rewrite_question


def test_follow_up_is_rewritten_from_the_history(monkeypatch) -> None:
    """A follow-up gets the model's standalone question, and the model sees the history."""
    sent = _fake_model(monkeypatch, ' "What is the average hourly rate of staff at S03?"\n')
    question = rewriter.rewrite_follow_up(Settings(), "What is their average rate?", HISTORY)
    assert question == "What is the average hourly rate of staff at S03?"
    payload = json.loads(sent[0])
    assert payload["question"] == "What is their average rate?"
    assert payload["earlier_messages"] == HISTORY


def test_a_summary_alone_is_enough_to_rewrite(monkeypatch) -> None:
    """Older turns kept only as a summary still count as earlier messages."""
    _fake_model(monkeypatch, "What is the return window for tents?")
    question = rewriter.rewrite_follow_up(Settings(), "And tents?", [], "Asked about footwear.")
    assert question == "What is the return window for tents?"


def test_a_failed_rewrite_keeps_the_question(monkeypatch) -> None:
    """A model error never fails the turn: the question is used as it is."""

    def broken(settings: Settings, payload: str) -> str:
        """Fail like a provider outage."""
        raise RuntimeError("model down")

    monkeypatch.setattr(rewriter, "_ask_model", broken)
    assert rewriter.rewrite_follow_up(Settings(), "And tents?", HISTORY) == "And tents?"


@pytest.mark.parametrize("reply", ["", "   ", "x" * 3000])
def test_unusable_replies_keep_the_question(reply: str) -> None:
    """An empty reply or one far longer than the question is not used."""
    assert rewriter.clean_rewrite(reply, "And tents?") == "And tents?"


def test_rewrite_input_keeps_recent_messages_only() -> None:
    """Only the most recent messages are sent, each cut to the character limit."""
    history = [{"role": "user", "content": str(n) * 5000} for n in range(10)]
    payload = json.loads(rewriter.rewrite_input("Q?", history, ""))
    messages = payload["earlier_messages"]
    assert len(messages) == rewriter.MAX_HISTORY_MESSAGES
    assert messages[0]["content"].startswith("4")
    assert all(len(item["content"]) == rewriter.MAX_MESSAGE_CHARS for item in messages)


def test_rewrite_uses_the_small_model_by_default(monkeypatch) -> None:
    """Without REWRITE_MODEL the rewrite uses the small summary model."""
    models: list[str | None] = []
    reply = SimpleNamespace(message=SimpleNamespace(content="Q?"))

    def build(settings: Settings, model: str | None = None, level: str | None = None) -> Mock:
        """Record the model name and return a fake chat model."""
        models.append(model)
        return Mock(chat=Mock(return_value=reply))

    monkeypatch.setattr(rewriter, "build_llm", build)
    rewriter._ask_model(Settings(gemini_summary_model="small-model"), "{}")
    assert models == ["small-model"]


def test_ask_rejects_history_and_conversation_together() -> None:
    """/ask takes earlier messages from one place only."""
    with pytest.raises(ValidationError):
        AskIn(query="And tents?", history=HISTORY, conversation_id=uuid4())


def test_ask_history_uses_sent_messages() -> None:
    """Sent history is used as it is, with no database read."""
    body = AskIn(query="And tents?", history=HISTORY)
    assert answer_pipeline.ask_history(Mock(), Settings(), body, uuid4(), uuid4()) == (HISTORY, "")


def test_ask_history_rejects_an_unknown_conversation(monkeypatch) -> None:
    """A conversation that is not the caller's, in this collection, gets 404."""
    monkeypatch.setattr(answer_pipeline, "conversation_title", lambda *args: None)
    body = AskIn(query="And tents?", conversation_id=uuid4())
    with pytest.raises(HTTPException) as caught:
        answer_pipeline.ask_history(Mock(), Settings(), body, uuid4(), uuid4())
    assert caught.value.status_code == 404


def test_ask_history_reads_the_transcript_when_memory_is_empty(monkeypatch) -> None:
    """With no working memory the committed transcript is read, and nothing is written."""
    store = Mock(get_messages=Mock(return_value=[]))
    monkeypatch.setattr(answer_pipeline, "conversation_title", lambda *args: "Staff")
    monkeypatch.setattr(answer_pipeline, "PostgresChatStore", lambda **kwargs: store)
    monkeypatch.setattr(answer_pipeline, "all_messages", lambda conn, cid: HISTORY)
    seed = Mock()
    monkeypatch.setattr(answer_pipeline, "seed_memory", seed)
    body = AskIn(query="And tents?", conversation_id=uuid4())
    assert answer_pipeline.ask_history(Mock(), Settings(), body, uuid4(), uuid4()) == (HISTORY, "")
    seed.assert_not_called()


def _patch_ask(monkeypatch, rewritten: str) -> list[str]:
    """Patch /ask's collection check, history, rewrite, and answer; return the questions asked."""
    asked: list[str] = []
    monkeypatch.setattr(routes, "authorize_collection", lambda *args: "ws")
    monkeypatch.setattr(routes, "ask_history", lambda *args: (HISTORY, ""))
    monkeypatch.setattr(routes, "collection_catalog", lambda *args: CATALOG)
    monkeypatch.setattr(routes, "rewrite_question", lambda *args: rewritten)

    def answer(conn, embedder, cid, body, include_contexts, settings) -> Answer:
        """Record the question and return a fixed answer."""
        asked.append(body.query)
        return Answer(answer="23.85", sources=[], route="sql")

    monkeypatch.setattr(routes, "answer_routed", answer)
    return asked


def test_ask_answers_the_rewritten_question_and_reports_it(monkeypatch) -> None:
    """/ask answers the standalone question and returns it in standalone_question."""
    asked = _patch_ask(monkeypatch, "Average hourly rate at store S03?")
    body = AskIn(query="What is their average rate?", history=HISTORY)
    result = routes.ask_collection(uuid4(), body, Mock(), Mock(), settings=Settings())
    assert asked == ["Average hourly rate at store S03?"]
    assert result.standalone_question == "Average hourly rate at store S03?"


def test_ask_leaves_standalone_question_empty_when_unchanged(monkeypatch) -> None:
    """A question the rewrite left alone reports no standalone_question."""
    _patch_ask(monkeypatch, "How many orders were cancelled?")
    body = AskIn(query="How many orders were cancelled?")
    result = routes.ask_collection(uuid4(), body, Mock(), Mock(), settings=Settings())
    assert result.standalone_question is None


def test_document_chat_searches_the_rewritten_question(monkeypatch) -> None:
    """Document chat searches the standalone question and shows it to the model with the
    user's own words, and the turn is saved under the user's words."""
    searched: list[str] = []
    captured: dict = {}
    monkeypatch.setattr(
        answer_pipeline,
        "retrieve_for_question",
        lambda conn, emb, cid, query, settings, multihop=False: searched.append(query) or [],
    )
    monkeypatch.setattr(answer_pipeline, "collection_prompt_settings", lambda conn, cid: {})
    monkeypatch.setattr(
        answer_pipeline, "turn_events", lambda **kwargs: captured.update(kwargs) or iter([])
    )
    turn = answer_pipeline.ChatTurn(uuid4(), HISTORY, "")
    body = SimpleNamespace(query="And tents?", conversation_id=uuid4())
    answer_pipeline.chat_events(
        Mock(), Mock(), uuid4(), "ws", body, Settings(), uuid4(),
        turn=turn, search_query="What is the return window for tents?",
    )
    assert searched == ["What is the return window for tents?"]
    assert captured["question"] == "And tents?"
    contents = json.loads(captured["contents"])
    assert contents["question"] == "And tents?\n(Read as: What is the return window for tents?)"
