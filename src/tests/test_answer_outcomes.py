"""How an answer ended: the fixed replies, the outcome counter, and the Langfuse trace scores."""

from typing import Any
from unittest.mock import Mock

import pytest
from opentelemetry import context as otel_context

from app.api import routes
from app.guardrails.refusals import ANSWER_REFUSAL, QUESTION_REFUSAL, answer_outcome
from app.observability.tracing import RequestTrace
from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE, OFF_TOPIC_REPLY
from app.utils.chat_stream import sse_frame


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (QUESTION_REFUSAL, "blocked_question"),
        (ANSWER_REFUSAL, "blocked_answer"),
        (f"  {OFF_TOPIC_REPLY}\n", "off_topic"),
        (INSUFFICIENT_EVIDENCE, "insufficient_evidence"),
        ("Mark Ablett's brother Robert came from Australia.", "answered"),
        (f"Partly answered. {INSUFFICIENT_EVIDENCE}", "answered"),
    ],
)
def test_fixed_replies_name_the_outcome(answer: str, outcome: str) -> None:
    """A whole fixed reply names its outcome; any other text is an answer."""
    assert answer_outcome(answer) == outcome


def _recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Capture the outcome counter's (route, outcome) pairs."""
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(routes, "record_answer_outcome", lambda r, o: seen.append((r, o)))
    return seen


def test_chat_outcome_comes_from_the_done_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deltas pass through untouched; the done frame's answer is counted once."""
    seen = _recorded(monkeypatch)
    frames = [
        sse_frame("delta", {"text": "The retrieved"}),
        sse_frame("done", {"message_id": "m", "answer": INSUFFICIENT_EVIDENCE, "citations": []}),
    ]
    trace = RequestTrace(None, otel_context.get_current())
    assert list(routes._counted(iter(frames), "hybrid", trace)) == frames
    assert seen == [("hybrid", "insufficient_evidence")]


def test_chat_error_frame_counts_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn that ends in an error event is counted as an error under its route."""
    seen = _recorded(monkeypatch)
    trace = RequestTrace(None, otel_context.get_current())
    list(routes._counted(iter([sse_frame("error", {"detail": "x"})]), "sql", trace))
    assert seen == [("sql", "error")]


def test_trace_is_scored_with_route_and_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route and outcome become categorical trace scores, filterable in the Traces table."""
    _recorded(monkeypatch)
    root: Any = Mock()
    routes._record_outcome(RequestTrace(root, otel_context.get_current()), "sql", "answered")
    scores = [call.kwargs for call in root.score_trace.call_args_list]
    assert scores == [
        {"name": "route", "value": "sql", "data_type": "CATEGORICAL"},
        {"name": "outcome", "value": "answered", "data_type": "CATEGORICAL"},
    ]


def test_scoring_does_nothing_when_tracing_is_off() -> None:
    """With no Langfuse root, score is a no-op."""
    RequestTrace(None, otel_context.get_current()).score("route", "hybrid")
