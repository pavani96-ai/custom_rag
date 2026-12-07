"""Tests for routing chat turns to a table answer or to document chat.

Routers, databases, and models are fakes.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api import answer_pipeline, question_router, routes
from app.observability.timing import StageClock
from app.rag.routing.executor import StepResult
from app.schema.models import Answer, PlanStep, QueryPlan
from app.utils.chat import ChatStatus


def _table_decision() -> SimpleNamespace:
    """Build a router decision that names one table."""
    return SimpleNamespace(route="sql", dataset_number=1, reason="test", multihop=False)


def _route_chat(monkeypatch, decision, **patches) -> question_router.RoutedChat | None:
    """Run routed_chat_answer with the given router decision and patched helpers."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: [object()])
    monkeypatch.setattr(question_router, "ready_documents", lambda conn, cid: [])
    monkeypatch.setattr(question_router, "_decide", lambda s, q, d, docs: decision)
    for name, value in patches.items():
        monkeypatch.setattr(question_router, name, value)
    settings = Mock(plan_max_parallel_steps=2)
    return question_router.routed_chat_answer(Mock(), Mock(), uuid4(), "Question?", settings)


def chat_settings() -> Mock:
    """Settings for a chat request: a mock with a real question-rail pool size."""
    return Mock(guardrails_question_workers=1)


def _patch_turn(monkeypatch, conversation_id=None) -> dict:
    """Patch the conversation open and the save; return the dict that collects the save."""
    saved: dict = {}
    monkeypatch.setattr(
        answer_pipeline, "_open_turn", lambda *args: (conversation_id or uuid4(), [], "")
    )

    def fake_persist(settings, cid, question, answer, citations) -> str:
        saved.update(question=question, answer=answer, citations=citations)
        return "message-1"

    monkeypatch.setattr(answer_pipeline, "persist_turn", fake_persist)
    return saved


def test_routed_chat_answer_yields_table_answer(monkeypatch) -> None:
    """A sql decision yields the table answer as one delta."""
    answer = Answer(answer="12 Europe pending", sources=[], retrieved_contexts=None)
    result = _route_chat(monkeypatch, _table_decision(), _answer_table=lambda *args: answer)
    assert result.route == "sql"
    assert list(result.deltas) == ["12 Europe pending"]


def test_routed_chat_answer_returns_none_for_hybrid_route(monkeypatch) -> None:
    """A hybrid decision leaves the question to the document path."""
    decision = SimpleNamespace(route="hybrid", dataset_number=None, multihop=False)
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
    monkeypatch.setattr(question_router, "connect_db", lambda *args, **kwargs: MagicMock())


def test_routed_chat_answer_streams_progress_then_the_multistep_answer(monkeypatch) -> None:
    """Multistep notes planning, each finished step, and writing, then streams the answer."""
    decision = SimpleNamespace(route="multistep", dataset_number=None, multihop=False)
    plan = _two_step_plan()
    outcomes = {1: "ok", 2: "not_found"}
    seen: list = []
    _no_database(monkeypatch)
    monkeypatch.setattr(question_router, "build_plan_llm", lambda *args: "llm")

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
    decision = SimpleNamespace(route="multistep", dataset_number=None, multihop=False)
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
    decision = SimpleNamespace(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf")
    monkeypatch.setattr(question_router, "document_for", lambda d, docs: document)
    result = _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: ["part 1", "part 2"],
        stream_summary=lambda settings, question, texts: iter(["Returns ", "30 days."]),
    )
    assert result.route == "summary"
    assert list(result.deltas) == ["## policy.pdf\n\n", "Returns ", "30 days."]


def test_routed_chat_answer_says_when_the_document_has_no_text(monkeypatch) -> None:
    """With no chunks to read, the stream says so instead of calling the model."""
    decision = SimpleNamespace(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf")
    monkeypatch.setattr(question_router, "document_for", lambda d, docs: document)
    result = _route_chat(
        monkeypatch, decision, load_document_texts=lambda settings, doc: [],
    )
    assert "".join(result.deltas) == "No text was found in policy.pdf to summarize."


def _failing_summary(*args) -> str:
    """A summary model call that fails."""
    raise TimeoutError("summary timed out")


@pytest.mark.parametrize("generic", [True, False])
def test_failed_chat_summary_streams_a_502_not_the_document_path(monkeypatch, generic) -> None:
    """A failed generic or focused summary call becomes a 502 inside the stream."""
    decision = SimpleNamespace(route="summary", document_number=1, multihop=False)
    document = SimpleNamespace(document_id="doc-1", filename="policy.pdf")
    monkeypatch.setattr(question_router, "document_for", lambda d, docs: document)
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

    result = _route_chat(monkeypatch, _table_decision(), _answer_table=broken)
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

    monkeypatch.setattr(answer_pipeline, "_open_turn", fake_open)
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
    monkeypatch.setattr(
        answer_pipeline, "record_first_token", lambda ms, route: recorded.append((ms, route))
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


def _broad_decision() -> SimpleNamespace:
    """Build a router decision for the broad route."""
    return SimpleNamespace(
        route="broad", dataset_number=None, document_number=None, reason="test", multihop=False
    )


def test_routed_chat_answer_streams_the_broad_answer(monkeypatch) -> None:
    """A broad decision streams the combining call of the community answers."""
    result = _route_chat(
        monkeypatch, _broad_decision(), relevant_reports=lambda *args: ["report"],
        stream_broad=lambda settings, question, reports: iter(["Theme ", "one."]),
    )
    assert result.route == "broad"
    assert list(result.deltas) == ["Theme ", "one."]


def test_broad_with_no_matching_community_uses_the_document_path(monkeypatch) -> None:
    """No community matches: no model call, and chat falls back to document search."""

    def no_stream(*args):
        raise AssertionError("no model call without reports")

    result = _route_chat(
        monkeypatch, _broad_decision(), relevant_reports=lambda *args: [], stream_broad=no_stream
    )
    assert result is None


def test_broad_graph_error_uses_the_document_path(monkeypatch) -> None:
    """A Neo4j error on the broad route is logged and the question uses document search."""

    def fail(*args):
        raise OSError("neo4j down")

    assert _route_chat(monkeypatch, _broad_decision(), relevant_reports=fail) is None


def test_ask_broad_without_answer_is_labeled_hybrid(monkeypatch) -> None:
    """/ask: when the broad route gives no answer, document search answers as hybrid."""
    monkeypatch.setattr(question_router, "list_datasets", lambda conn, cid: [])
    monkeypatch.setattr(question_router, "ready_documents", lambda conn, cid: [])
    monkeypatch.setattr(question_router, "_decide", lambda s, q, d, docs: _broad_decision())
    monkeypatch.setattr(question_router, "relevant_reports", lambda *args: ["report"])
    monkeypatch.setattr(question_router, "answer_broad", lambda *args: None)
    fallback = Answer(answer="from documents", sources=[], retrieved_contexts=None)
    monkeypatch.setattr(question_router, "answer_documents", lambda *args: fallback)
    body = question_router.SearchIn(query="Main themes?")
    answer = question_router.answer_routed(Mock(), Mock(), uuid4(), body, False, Mock())
    assert answer.route == "hybrid" and answer.answer == "from documents"
