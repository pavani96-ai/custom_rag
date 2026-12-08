"""Tests for stage timing and the chat timing log. No provider is called."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from route_patches import patch_routes

from app.api import answer_pipeline
from app.observability import tracing
from app.observability.tracing import StageClock


def test_unreached_stage_has_no_elapsed_time() -> None:
    """A stage that was never marked reports None, not zero."""
    clock = StageClock()

    assert clock.elapsed_ms("first_token") is None


def test_first_mark_for_a_stage_is_kept() -> None:
    """A later mark for the same stage does not move the recorded time."""
    clock = StageClock()
    clock.mark("first_token")
    first = clock.elapsed_ms("first_token")

    clock.mark("first_token")

    assert first is not None and first >= 0
    assert clock.elapsed_ms("first_token") == first


def test_turn_logs_timing_fields(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A streamed turn logs retrieval and first-token times with the conversation ID only."""
    logger = Mock()
    patch_routes(monkeypatch, "logger", logger)
    patch_routes(monkeypatch, "persist_turn", lambda *args: "message-id")
    clock = StageClock()
    clock.mark("retrieval")
    conversation_id = uuid4()

    # With no sources the answer is the fixed insufficient-evidence text, streamed as one delta.
    events = "".join(
        answer_pipeline.turn_events(
            llm=None, settings=Mock(), conversation_id=conversation_id, question="Anything?",
            contents="{}", instruction="rules", sources=[], clock=clock,
        )
    )

    assert "event: done" in events
    logger.info.assert_called_once()
    event_name, fields = logger.info.call_args.args[0], logger.info.call_args.kwargs
    assert event_name == "chat_timing"
    assert fields["conversation_id"] == str(conversation_id)
    assert fields["retrieval_ms"] is not None
    assert fields["first_token_ms"] is not None
    assert "question" not in fields and "answer" not in fields


def test_timed_stage_logs_failed_stage(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A failing stage still logs its duration, and the error reaches the caller."""
    logger = Mock()
    monkeypatch.setattr(tracing, "logger", logger)

    with pytest.raises(ValueError):
        with tracing.timed_stage("rerank"):
            raise ValueError("provider down")

    logger.info.assert_called_once()
    assert logger.info.call_args.args[0] == "stage_timing"
    assert logger.info.call_args.kwargs["stage"] == "rerank"
    assert logger.info.call_args.kwargs["duration_ms"] >= 0
