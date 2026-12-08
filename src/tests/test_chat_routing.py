"""Tests for routing chat turns to a table answer or to document chat.

Routers, databases, and models are fakes.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from route_patches import patch_routes

from app.api import answer_pipeline, question_router, routes
from app.observability.tracing import StageClock
from app.rag.services import summary_pipeline
from app.rag.services.multistep_pipeline import StepResult
from app.schema.models import (
    Answer,
    CitedPassage,
    Passage,
    PlanStep,
    QueryPlan,
    RouteDecision,
)
from app.utils.chat_stream import ChatStatus


def _table_decision() -> SimpleNamespace:
    """Build a router decision that names one table."""
    return RouteDecision(route="sql", dataset_number=1, reason="test", multihop=False)


def _route_chat(monkeypatch, decision, **patches) -> question_router.RoutedChat | None:
    """Run routed_chat_answer with the given router decision and patched helpers."""
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: [object()])
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "_decide", lambda s, q, d, docs: decision)
    for name, value in patches.items():
        patch_routes(monkeypatch, name, value)
    settings = Mock(plan_max_parallel_steps=2)
    return question_router.routed_chat_answer(Mock(), Mock(), uuid4(), "Question?", settings)


def chat_settings() -> Mock:
    """Settings for a chat request: a mock with a real question-rail pool size."""
    return Mock(guardrails_question_workers=1)


def _patch_turn(monkeypatch, conversation_id=None) -> dict:
    """Patch the conversation open and the save; return the dict that collects the save."""
    saved: dict = {}
    patch_routes(monkeypatch, "_open_turn", lambda *args: (conversation_id or uuid4(), [], "")
    )

    def fake_persist(settings, cid, question, answer, citations) -> str:
        saved.update(question=question, answer=answer, citations=citations)
        return "message-1"

    patch_routes(monkeypatch, "persist_turn", fake_persist)
    return saved


def test_routed_chat_answer_yields_table_answer(monkeypatch) -> None:
    """A sql decision yields the table answer as one delta."""
    answer = Answer(answer="12 Europe pending", sources=[], retrieved_contexts=None)
    result = _route_chat(monkeypatch, _table_decision(), answer_table=lambda *args: answer)
    assert result.route == "sql"
    assert list(result.deltas) == ["12 Europe pending"]


def test_routed_chat_answer_returns_none_for_hybrid_route(monkeypatch) -> None:
    """A hybrid decision leaves the question to the document path."""
    decision = RouteDecision(route="hybrid", dataset_number=None, multihop=False)
    assert _route_chat(monkeypatch, decision) is None


def _two_step_plan() -> QueryPlan:
    """A plan with two independent table steps."""
    return QueryPlan(
        steps=[
            PlanStep(id=1, question="A?", source="table", table_number=1),
            PlanStep(id=2, question="B?", source="table", table_number=1),
        ]
    )


def _no_database(monkeypatch) -> None:
    """Make the stream's own database connection a fake."""
    patch_routes(monkeypatch, "connect_db", lambda *args, **kwargs: MagicMock())


def test_routed_chat_answer_streams_progress_then_the_multistep_answer(monkeypatch) -> None:
    """Multistep notes planning, each finished step, and writing, then streams the answer."""
    decision = RouteDecision(route="multistep", dataset_number=None, multihop=False)
    plan = _two_step_plan()
    outcomes = {1: "ok", 2: "not_found"}
    seen: list = []
    _no_database(monkeypatch)
    patch_routes(monkeypatch, "build_plan_llm", lambda *args: "llm")

    def stream(llm, question, step_results):
        """Record the step results and stream two pieces."""
        seen.append([result.step.id for result in step_results])
        return iter(["com", "bined"])

    result = _route_chat(
        monkeypatch, decision, _plan=lambda *args: plan,
        _step_runner=lambda *args: lambda step, inputs: StepResult(step, outcomes[step.id]),
        synthesize_stream=stream,
    )
    assert result.route == "multistep"
    pieces = list(result.deltas)
    notes = [piece.text for piece in pieces if isinstance(piece, ChatStatus)]
    assert notes[0] == "Planning the steps"
    # Steps run at the same time, so either may finish first.
    assert sorted(note.split(" of 2 ")[1] for note in notes[1:3]) == ["done", "found nothing"]
    assert notes[3] == "Writing the answer"
    assert pieces[-2:] == ["com", "bined"]
    assert seen == [[1, 2]]


def _no_documents(*args) -> Answer:
    """Document search must not run for a table question."""
    raise AssertionError("document search ran")


def test_failed_plan_raises_inside_the_stream_without_document_search(monkeypatch) -> None:
    """When planning fails, the multistep stream raises a 502; documents are not searched."""
    decision = RouteDecision(route="multistep", dataset_number=None, multihop=False)
    _no_database(monkeypatch)
    result = _route_chat(
        monkeypatch, decision, _plan=lambda *args: None, answer_documents=_no_documents,
    )
    deltas = iter(result.deltas)
    assert next(deltas) == ChatStatus("Planning the steps")
    with pytest.raises(HTTPException) as caught:
        next(deltas)
    assert caught.value.status_code == 502


def test_status_notes_become_status_events_and_are_not_answer_text() -> None:
    """A ChatStatus is sent as a status event; only text is returned as the answer."""
    frames = answer_pipeline._stream_visible(
        iter([ChatStatus("Planning the steps"), "Hello [1]", " there"]), StageClock()
    )
    sent: list[str] = []
    try:
        while True:
            sent.append(next(frames))
    except StopIteration as stop:
        text = stop.value
    assert sent[0] == 'event: status\ndata: {"text": "Planning the steps"}\n\n'
    assert all(frame.startswith("event: delta") for frame in sent[1:])
    assert text == "Hello there"


def test_routed_chat_answer_streams_the_summary(monkeypatch) -> None:
    """A summary streams its heading, the summary pieces, then ends."""
    decision = RouteDecision(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf", title="")
    patch_routes(monkeypatch, "document_for", lambda d, docs: document)
    result = _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: ["part 1", "part 2"],
        stream_summary=lambda settings, question, texts: iter(["Returns ", "30 days."]),
    )
    assert result.route == "summary"
    assert list(result.deltas) == [
        ChatStatus("Writing the summary of policy.pdf"),
        "## policy.pdf\n\n", "Returns ", "30 days.",
    ]


def test_routed_chat_answer_says_when_the_document_has_no_text(monkeypatch) -> None:
    """With no chunks to read, the stream says so instead of calling the model."""
    decision = RouteDecision(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf", title="")
    patch_routes(monkeypatch, "document_for", lambda d, docs: document)
    result = _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: [],
    )
    text = [item for item in result.deltas if not isinstance(item, ChatStatus)]
    assert "".join(text) == "No text was found in policy.pdf to summarize."


def _failing_summary(*args) -> str:
    """A summary model call that fails."""
    raise TimeoutError("summary timed out")


@pytest.mark.parametrize("generic", [True, False])
def test_failed_chat_summary_streams_a_502_not_the_document_path(monkeypatch, generic) -> None:
    """A failed generic or focused summary call becomes a 502 inside the stream."""
    decision = RouteDecision(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf", title="")
    patch_routes(monkeypatch, "document_for", lambda d, docs: document)
    result = _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: ["part 1"],
        summary_focus=lambda settings, question, name: "generic" if generic else "focused",
        generic_summary=_failing_summary, stream_summary=_failing_summary,
        answer_documents=_no_documents,
    )
    assert result is not None and result.route == "summary"
    with pytest.raises(HTTPException) as caught:
        list(result.deltas)
    assert caught.value.status_code == 502
    assert "policy.pdf" in caught.value.detail and "TimeoutError" in caught.value.detail


def test_failed_table_streams_an_error_not_the_document_path(monkeypatch) -> None:
    """If the table query fails, chat gets a stream that raises the 502, never None."""

    def broken(*args) -> Answer:
        raise HTTPException(status_code=502, detail="The query on sales.csv failed.")

    result = _route_chat(monkeypatch, _table_decision(), answer_table=broken)
    assert result is not None and result.route == "sql"
    with pytest.raises(HTTPException):
        list(result.deltas)


def test_a_routed_502_becomes_an_error_event_and_no_saved_turn(monkeypatch) -> None:
    """A failed table query or plan is sent as an error event with its detail."""
    saved = _patch_turn(monkeypatch, uuid4())

    def failing():
        raise HTTPException(status_code=502, detail="Planning the steps failed.")
        yield ""

    body = SimpleNamespace(query="How many?", conversation_id=None)
    events = list(
        answer_pipeline.routed_chat_events(Mock(), uuid4(), "ws", body, Mock(), uuid4(), failing())
    )
    assert events[-1] == 'event: error\ndata: {"detail": "Planning the steps failed."}\n\n'
    assert saved == {}


def test_routed_chat_events_opens_turn_before_streaming(monkeypatch) -> None:
    """The conversation is opened when the events are built, not when they are streamed.

    The route's database connection closes after the route returns, so a lazy open fails.
    """
    opened = []

    def fake_open(*args) -> tuple:
        opened.append(True)
        return uuid4(), [], ""

    patch_routes(monkeypatch, "_open_turn", fake_open)
    body = SimpleNamespace(query="How many?", conversation_id=None)
    answer_pipeline.routed_chat_events(Mock(), uuid4(), "ws", body, Mock(), uuid4(), iter(["12"]))
    assert opened == [True]


def test_routed_chat_events_streams_and_saves_turn(monkeypatch) -> None:
    """A routed answer streams as one delta and is saved with no citations."""
    conversation_id = uuid4()
    saved = _patch_turn(monkeypatch, conversation_id)
    body = SimpleNamespace(query="How many Europe pending?", conversation_id=None)
    events = list(
        answer_pipeline.routed_chat_events(
            Mock(), uuid4(), "ws", body, Mock(), uuid4(), iter(["12 Europe pending"])
        )
    )
    assert len(events) == 3
    assert "conversation" in events[0]
    assert "12 Europe pending" in events[1]
    assert "message-1" in events[2]
    assert saved == {
        "question": "How many Europe pending?", "answer": "12 Europe pending", "citations": [],
    }


def test_routed_chat_events_sends_each_delta(monkeypatch) -> None:
    """Each delta is its own SSE delta frame, then the turn is saved once."""
    saved = _patch_turn(monkeypatch)
    body = SimpleNamespace(query="Which patient?", conversation_id=None)
    events = list(
        answer_pipeline.routed_chat_events(
            Mock(), uuid4(), "ws", body, Mock(), uuid4(), iter(["SYN-0014", " has 154"])
        )
    )
    assert [event.split("\n")[0] for event in events] == [
        "event: conversation", "event: delta", "event: delta", "event: done",
    ]
    assert saved["answer"] == "SYN-0014 has 154"


def test_routed_chat_events_removes_citation_markers(monkeypatch) -> None:
    """Citation markers are removed, so the turn saves without citations."""
    saved = _patch_turn(monkeypatch)
    body = SimpleNamespace(query="Which patient?", conversation_id=None)
    deltas = iter(["SYN-0014 has 154 mg/dL [", "1]."])
    events = list(
        answer_pipeline.routed_chat_events(Mock(), uuid4(), "ws", body, Mock(), uuid4(), deltas)
    )
    assert "[1]" not in saved["answer"]
    assert saved["citations"] == []
    assert all("[1]" not in event for event in events)


def _patch_chat_stream(monkeypatch, rewritten: str = "How many?") -> SimpleNamespace:
    """Patch the collection check, turn opening, and rewrite; return the opened turn."""
    turn = SimpleNamespace(conversation_id=uuid4(), history=[], summary="")
    monkeypatch.setattr(routes, "authorize_collection", lambda *args, **kwargs: "ws")
    monkeypatch.setattr(routes, "open_chat_turn", lambda *args: turn)
    monkeypatch.setattr(routes, "collection_catalog", lambda *args: "")
    monkeypatch.setattr(routes, "rewrite_question", lambda *args: rewritten)
    return turn


def test_chat_stream_routes_the_rewritten_follow_up(monkeypatch) -> None:
    """The router and document search get the rewritten question; the turn is opened once."""
    turn = _patch_chat_stream(monkeypatch, rewritten="Average hourly rate at store S03?")
    asked: list[str] = []
    document_events = Mock(return_value=iter([]))
    monkeypatch.setattr(
        routes, "routed_chat_answer",
        lambda conn, emb, cid, question, s, search=None: asked.append(question),
    )
    monkeypatch.setattr(routes, "chat_events", document_events)
    body = SimpleNamespace(query="What is their average rate?", conversation_id=uuid4())
    routes.chat_stream(uuid4(), body, Mock(), Mock(), chat_settings(), uuid4())
    assert asked == ["Average hourly rate at store S03?"]
    kwargs = document_events.call_args.kwargs
    assert kwargs["turn"] is turn
    assert kwargs["search_query"] == "Average hourly rate at store S03?"
    assert isinstance(kwargs["clock"], StageClock)


def test_chat_stream_uses_routed_path_when_router_answers(monkeypatch) -> None:
    """A table answer streams through the routed path and skips document chat."""
    routed_events = Mock(return_value=iter([]))
    document_events = Mock(return_value=iter([]))
    _patch_chat_stream(monkeypatch)
    routed = question_router.RoutedChat("sql", iter(["table answer"]))
    monkeypatch.setattr(routes, "routed_chat_answer", lambda *args: routed)
    monkeypatch.setattr(routes, "routed_chat_events", routed_events)
    monkeypatch.setattr(routes, "chat_events", document_events)
    body = SimpleNamespace(query="How many?", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), chat_settings(), uuid4())
    routed_events.assert_called_once()
    document_events.assert_not_called()


def test_chat_stream_uses_document_path_otherwise(monkeypatch) -> None:
    """Without a routed answer, the chat route uses document chat as before."""
    routed_events = Mock(return_value=iter([]))
    document_events = Mock(return_value=iter([]))
    _patch_chat_stream(monkeypatch)
    monkeypatch.setattr(routes, "routed_chat_answer", lambda *args: None)
    monkeypatch.setattr(routes, "routed_chat_events", routed_events)
    monkeypatch.setattr(routes, "chat_events", document_events)
    body = SimpleNamespace(query="Why?", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), chat_settings(), uuid4())
    document_events.assert_called_once()
    routed_events.assert_not_called()


def test_routed_turn_records_first_token_with_its_route(monkeypatch) -> None:
    """A routed turn records its first-token time on the request's clock, labeled by route."""
    _patch_turn(monkeypatch)
    recorded: list[tuple[float, str]] = []
    patch_routes(monkeypatch, "record_first_token", lambda ms, route: recorded.append((ms, route))
    )
    clock = StageClock()
    body = SimpleNamespace(query="How many?", conversation_id=None)
    events = answer_pipeline.routed_chat_events(
        Mock(), uuid4(), "ws", body, Mock(), uuid4(), iter(["9"]), route="multistep", clock=clock
    )
    list(events)
    assert [route for _, route in recorded] == ["multistep"]
    assert recorded[0][0] == clock.elapsed_ms("first_token")


def test_chat_stream_starts_the_clock_before_rewrite_and_routing(monkeypatch) -> None:
    """The first-token clock starts when the request arrives, so it includes the rewrite and
    the router, and the same clock reaches the routed turn."""
    order: list[str] = []
    clocks: list = []

    def make_clock() -> StageClock:
        """Record when the clock is created."""
        order.append("clock")
        clocks.append(StageClock())
        return clocks[-1]

    _patch_chat_stream(monkeypatch)
    monkeypatch.setattr(routes, "StageClock", make_clock)
    monkeypatch.setattr(
        routes, "rewrite_question", lambda *args: order.append("rewrite") or "How many?"
    )
    routed = question_router.RoutedChat("sql", iter(["9"]))
    monkeypatch.setattr(routes, "routed_chat_answer", lambda *args: order.append("route") or routed)
    routed_events = Mock(return_value=iter([]))
    monkeypatch.setattr(routes, "routed_chat_events", routed_events)
    body = SimpleNamespace(query="How many?", conversation_id=None)
    routes.chat_stream(uuid4(), body, Mock(), Mock(), chat_settings(), uuid4())
    assert order == ["clock", "rewrite", "route"]
    assert routed_events.call_args.kwargs["clock"] is clocks[0]
    assert routed_events.call_args.kwargs["route"] == "sql"


def _spread_decision() -> RouteDecision:
    """Build the decision a broad router choice becomes: hybrid with spread search."""
    return RouteDecision(route="hybrid", spread=True, reason="test")


def test_broad_choice_uses_the_document_chat_path_with_spread_search(monkeypatch) -> None:
    """Chat: a broad question goes to the document path, and its search is spread."""
    search = question_router.SearchIn(query="Main themes?")
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: [])
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "_decide", lambda s, q, d, docs: _spread_decision())
    result = question_router.routed_chat_answer(
        Mock(), Mock(), uuid4(), "Main themes?", Mock(), search
    )
    assert result is None and search.spread is True


def test_ask_broad_choice_is_answered_by_spread_document_search(monkeypatch) -> None:
    """/ask: a broad question is answered by document search with spread on, labeled hybrid."""
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: [])
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "_decide", lambda s, q, d, docs: _spread_decision())
    fallback = Answer(answer="from documents", sources=[], retrieved_contexts=None)
    body = question_router.SearchIn(query="Main themes?")
    searched: list = []
    patch_routes(monkeypatch, "answer_documents",
        lambda db, emb, cid, body, contexts, settings: searched.append(body) or fallback,
    )
    answer = question_router.answer_routed(Mock(), Mock(), uuid4(), body, False, Mock())
    assert answer.route == "hybrid" and answer.answer == "from documents"
    assert searched[0].spread is True
    assert searched[0].spread is True  # the fallback searches each document (2026-12-08)


def _off_topic_decision() -> RouteDecision:
    """Build a router decision that the question is about nothing in the collection."""
    return RouteDecision(route="off_topic", confidence=0.9, reason="test")


def _no_search(*args, **kwargs):
    """Fail the test if a search, summary, or table answer runs."""
    raise AssertionError("an off-topic question must not be searched or answered")


def test_chat_off_topic_is_refused_with_no_search(monkeypatch) -> None:
    """Chat: an off_topic decision streams the fixed refusal and runs no pipeline."""
    result = _route_chat(
        monkeypatch, _off_topic_decision(), answer_documents=_no_search,
        answer_table=_no_search, stream_summary=_no_search, stream_multistep=_no_search,
    )
    assert result.route == "off_topic"
    assert list(result.deltas) == [question_router.OFF_TOPIC_REPLY]


def test_ask_off_topic_is_refused_with_no_search(monkeypatch) -> None:
    """/ask: an off_topic decision returns the fixed refusal, labeled off_topic, unsearched."""
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: [])
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "_decide", lambda s, q, d, docs: _off_topic_decision())
    patch_routes(monkeypatch, "answer_documents", _no_search)
    body = question_router.SearchIn(query="What is the plot of another book?")
    answer = question_router.answer_routed(Mock(), Mock(), uuid4(), body, False, Mock())
    assert (answer.route, answer.answer) == ("off_topic", question_router.OFF_TOPIC_REPLY)
    assert answer.sources == []


def test_summary_document_list_leaves_out_table_files() -> None:
    """The 'name a document' reply lists text documents only: a table is never summarized."""
    documents = [
        question_router.DocumentSummary(document_id="t", filename="annual.csv"),
        question_router.DocumentSummary(document_id="p", filename="paper.pdf"),
    ]
    text = summary_pipeline._document_prompt(documents)
    assert "paper.pdf" in text and "annual.csv" not in text


def test_document_chat_sends_a_writing_status_before_the_answer(monkeypatch) -> None:
    """The document chat stream names its passages and documents before the first words."""
    monkeypatch.setattr(answer_pipeline, "answer_deltas", lambda *args: iter(["Yes [1]."]))
    monkeypatch.setattr(answer_pipeline, "persist_turn", lambda *args: "m1")
    sources = [_cited(1, "a"), _cited(2, "a"), _cited(3, "b")]
    frames = list(answer_pipeline.turn_events(
        llm=Mock(), settings=Mock(), conversation_id=uuid4(), question="Q?",
        contents="", sources=sources, instruction="",
    ))
    assert frames[1].startswith("event: status")
    assert "Found 3 passages in 2 documents" in frames[1]
    assert frames[2].startswith("event: delta")


def test_writing_status_uses_singular_nouns() -> None:
    """One passage from one document reads in the singular."""
    text = answer_pipeline.writing_status([_cited(1, "a")])
    assert text.startswith("Found 1 passage in 1 document ·")


def test_summary_stream_starts_with_a_status_naming_the_file(monkeypatch) -> None:
    """A routed summary sends "Writing the summary of <file>" before its text."""
    document = SimpleNamespace(filename="raptor_2024.pdf", document_id="d1")
    decision = RouteDecision(route="summary", document_number=1)
    deltas = question_router._summary_status(decision, [document], iter(["## raptor", "text"]))
    items = list(deltas)
    assert items[0] == ChatStatus("Writing the summary of raptor_2024.pdf")
    assert items[1:] == ["## raptor", "text"]


def _cited(source_id: int, document: str) -> Any:
    """A cited passage from the named document (its ID is derived from the name)."""
    document_id = {"a": "00000000-0000-4000-8000-0000000000aa",
                   "b": "00000000-0000-4000-8000-0000000000bb"}[document]
    passage = Passage(chunk_id=uuid4(), document_id=document_id, filename=f"{document}.pdf",
                      page=1, text="t", score=1.0)
    return CitedPassage(source_id=source_id, passage=passage, rerank_score=1.0)
