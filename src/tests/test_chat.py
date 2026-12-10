"""Tests for chat turns: citation checks, streamed events, saved turns, and the chat routes.

Gemini, the database, and storage are replaced by fakes. No test calls a real service.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from async_fakes import aresult, collect
from fastapi.testclient import TestClient
from google.auth.exceptions import GoogleAuthError
from route_patches import patch_routes

from app.api import answer_pipeline, auth, routes
from app.api.main import app
from app.guardrails.refusals import ANSWER_REFUSAL
from app.rag.prompts.prompts import (
    GENERATION_UNAVAILABLE,
)
from app.rag.storage.document_storage import LocalStorage
from app.schema.models import CitedPassage, Passage
from app.utils.chat_stream import (
    CitationMarkerFilter,
    citations_are_valid,
    cited_ids,
    strip_citation_markers,
)

pytestmark = pytest.mark.anyio
NO_RAILS = Mock(guardrails_enabled=False)


def passage(source_id: int, text: str) -> CitedPassage:
    """Build a cited passage for tests."""
    return CitedPassage(
        source_id=source_id,
        rerank_score=0.9,
        passage=Passage(
            chunk_id=uuid4(), document_id=uuid4(), filename="guide.pdf", page=3, text=text,
            score=0.5,
        ),
    )


async def chunks(*texts: str) -> AsyncIterator[SimpleNamespace]:
    """Fake streamed chunks from the LlamaIndex model."""
    for text in texts:
        yield SimpleNamespace(delta=text)


def parse_events(body: str) -> list[tuple[str, dict]]:
    """Split a server-sent event body into (event, data) pairs."""
    events = []
    for frame in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_cited_ids_are_distinct_and_in_order() -> None:
    """Repeated markers count once, and order follows the answer text."""
    assert cited_ids("First [2], then [1], and [2] again.") == [2, 1]
    assert cited_ids("Both [1, 2] and [3][1].") == [1, 2, 3]
    assert cited_ids("No citations here.") == []


def test_citations_must_refer_to_supplied_passages() -> None:
    """IDs outside 1..count are rejected."""
    assert citations_are_valid([1, 2], 2)
    assert citations_are_valid([], 0)
    assert not citations_are_valid([3], 2)
    assert not citations_are_valid([0], 2)


async def test_turn_streams_deltas_then_saves_cited_turn(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Deltas stream in order, the turn is saved once, and done carries the cited passage."""
    sources = [passage(1, "Memos are sensitive."), passage(2, "Other text.")]
    client = Mock()
    client.astream_chat = AsyncMock(return_value=chunks("Memos are sensitive [1].", ""))
    saved = {}

    async def fake_persist(settings, conversation_id, question, answer, citations):  # type: ignore[no-untyped-def]
        saved.update(question=question, answer=answer, citations=citations)
        return "message-id"

    patch_routes(monkeypatch, "persist_turn", fake_persist)
    conversation_id = uuid4()
    body = "".join(
        await collect(
            answer_pipeline.turn_events(
                llm=client, settings=NO_RAILS, conversation_id=conversation_id,
                question="Are memos sensitive?", contents="{}", instruction="rules",
                sources=sources,
            )
        )
    )
    events = parse_events(body)

    assert events[0] == ("conversation", {"conversation_id": str(conversation_id)})
    assert events[1] == ("status", {"text": answer_pipeline.writing_status(sources)})
    assert events[2] == ("delta", {"text": "Memos are sensitive."})
    done = events[-1]
    assert done[0] == "done"
    assert done[1]["answer"] == "Memos are sensitive."
    assert [c["source_id"] for c in done[1]["citations"]] == [1]
    assert saved["citations"][0]["passage"]["text"] == "Memos are sensitive."


async def test_turn_ends_with_the_same_answer_check_as_ask(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """An answer the rail refuses reaches `done` and the saved turn as the refusal, as in /ask."""
    client = Mock()
    client.astream_chat = AsyncMock(return_value=chunks("Memos are sensitive [1].", ""))
    checked = AsyncMock(return_value=True)
    monkeypatch.setattr(answer_pipeline, "answer_refused", checked)
    saved = {}

    async def fake_persist(settings, conversation_id, question, answer, citations):  # type: ignore[no-untyped-def]
        saved.update(answer=answer, citations=citations)
        return "message-id"

    patch_routes(monkeypatch, "persist_turn", fake_persist)
    events = parse_events("".join(await collect(answer_pipeline.turn_events(
        llm=client, settings=Mock(), conversation_id=uuid4(), question="Are memos sensitive?",
        contents="{}", instruction="rules", sources=[passage(1, "Memos are sensitive.")],
    ))))
    assert events[-1][1]["answer"] == ANSWER_REFUSAL and events[-1][1]["citations"] == []
    assert saved == {"answer": ANSWER_REFUSAL, "citations": []}
    assert checked.await_args.args[1:] == ("Are memos sensitive?", "Memos are sensitive.", "hybrid")


async def test_turn_with_invalid_citation_reports_error_and_saves_nothing(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """An answer citing a passage that was not supplied is not saved."""
    client = Mock()
    client.astream_chat = AsyncMock(return_value=chunks("Wrong source [5]."))
    persist = AsyncMock()
    patch_routes(monkeypatch, "persist_turn", persist)
    body = "".join(
        await collect(
            answer_pipeline.turn_events(
                llm=client, settings=NO_RAILS, conversation_id=uuid4(), question="q",
                contents="{}", instruction="rules", sources=[passage(1, "text")],
            )
        )
    )
    assert parse_events(body)[-1][0] == "error"
    persist.assert_not_called()


async def test_gemini_failure_reports_error_without_saving(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A provider error or a timeout becomes an error event, and the turn is not saved."""
    for failure in (GoogleAuthError("no credentials"), TimeoutError()):
        client = Mock()
        client.astream_chat = AsyncMock(side_effect=failure)
        persist = AsyncMock()
        patch_routes(monkeypatch, "persist_turn", persist)
        body = "".join(
            await collect(
                answer_pipeline.turn_events(
                    llm=client, settings=NO_RAILS, conversation_id=uuid4(), question="q",
                    contents="{}", instruction="rules", sources=[passage(1, "text")],
                )
            )
        )
        assert parse_events(body)[-1] == ("error", {"detail": GENERATION_UNAVAILABLE})
        persist.assert_not_called()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Test client with the database and storage replaced by fakes."""
    monkeypatch.setattr(
        auth, "collection_membership", aresult(lambda conn, cid, uid: (str(uuid4()), "owner"))
    )
    app.dependency_overrides[routes.get_db] = lambda: None
    app.dependency_overrides[routes.get_storage] = lambda: LocalStorage(tmp_path)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_chat_stream_rejects_unknown_collection(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A question for a missing collection gets 404 before any retrieval."""
    monkeypatch.setattr(auth, "collection_membership", aresult(lambda conn, cid, uid: None))
    response = client.post(f"/collections/{uuid4()}/chat/stream", json={"query": "hi"})
    assert response.status_code == 404


def test_strip_citation_markers_removes_markers_and_spaces_before_them() -> None:
    """Markers such as [1] and [2, 3] disappear with the space before them; other brackets stay."""
    text = "A fact [1]. Next [2, 3] item [x]."
    assert strip_citation_markers(text) == "A fact. Next item [x]."


def test_marker_filter_drops_a_marker_split_across_deltas() -> None:
    """A marker that arrives in pieces is removed, and its leading space goes with it."""
    marker_filter = CitationMarkerFilter()
    pieces = ["The sky is blue", " [", "1", "]."]
    visible = "".join(marker_filter.feed(piece) for piece in pieces) + marker_filter.flush()
    assert visible == "The sky is blue."
