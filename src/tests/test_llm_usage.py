"""Tests for per-call token and cost logging. Events are built by hand; no provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    MessageRole,
)
from llama_index.core.instrumentation.events.llm import (
    LLMChatEndEvent,
    LLMChatStartEvent,
    LLMCompletionEndEvent,
    LLMCompletionStartEvent,
)
from typesafe_sdk import ChoiceAnswer, Usage

from app.config.settings import Settings
from app.observability import llm_usage
from app.rag.routing import classifier
from app.schema.models import RouteAnswers

USAGE = {
    "usage_metadata": {
        "prompt_token_count": 1000, "candidates_token_count": 100, "thoughts_token_count": 50,
    }
}
PRICES = Settings(
    gemini_model="gemini-main", gemini_input_price_per_mtok=1.0, gemini_output_price_per_mtok=2.0,
    llm_prices_per_mtok={"gemini-small": (1.5, 9.0)},
)


def capture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every llm_usage log line and every metric call; return the log lines."""
    lines: list[dict[str, Any]] = []
    monkeypatch.setattr(llm_usage, "get_settings", lambda: PRICES)
    monkeypatch.setattr(
        llm_usage.logger, "info", lambda event, **fields: lines.append({"event": event, **fields})
    )
    monkeypatch.setattr(llm_usage, "record_llm_usage", lambda *args: None)
    return lines


def chat_call(handler: llm_usage.UsageEventHandler, span: str, model: str, raw: Any) -> None:
    """Send the start and end events of one chat call."""
    message = ChatMessage(role=MessageRole.USER, content="q")
    handler.handle(
        LLMChatStartEvent(
            span_id=span, messages=[message], additional_kwargs={}, model_dict={"model": model}
        )
    )
    response = ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content="a"), raw=raw)
    handler.handle(LLMChatEndEvent(span_id=span, messages=[message], response=response))


def test_chat_call_logs_tokens_stage_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """One chat call gives one line: its stage, model, tokens (thinking as output), and cost."""
    lines = capture(monkeypatch)
    with llm_usage.llm_stage("planner"):
        chat_call(llm_usage.UsageEventHandler(), "s1", "models/gemini-small", USAGE)
    assert len(lines) == 1
    line = lines[0]
    assert (line["event"], line["stage"], line["model"]) == ("llm_usage", "planner", "gemini-small")
    assert (line["input_tokens"], line["output_tokens"]) == (1000, 150)
    assert line["cost_usd"] == pytest.approx((1000 * 1.5 + 150 * 9.0) / 1_000_000)
    assert line["duration_ms"] >= 0


def test_completion_call_is_logged_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completion call is paired by span and logged once, under the stage it started in."""
    lines = capture(monkeypatch)
    handler = llm_usage.UsageEventHandler()
    with llm_usage.llm_stage("table_sql"):
        handler.handle(
            LLMCompletionStartEvent(
                span_id="s2", prompt="p", additional_kwargs={}, model_dict={"model": "gemini-main"}
            )
        )
    handler.handle(
        LLMCompletionEndEvent(
            span_id="s2", prompt="p", response=CompletionResponse(text="SELECT 1", raw=USAGE)
        )
    )
    assert [(line["stage"], line["model"]) for line in lines] == [("table_sql", "gemini-main")]
    assert lines[0]["cost_usd"] == pytest.approx((1000 * 1.0 + 150 * 2.0) / 1_000_000)


def test_missing_usage_logs_the_call_without_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """A response that reports no usage is still logged, with empty tokens and cost."""
    lines = capture(monkeypatch)
    chat_call(llm_usage.UsageEventHandler(), "s3", "gemini-main", None)
    assert lines[0]["stage"] == "other"
    assert (lines[0]["input_tokens"], lines[0]["cost_usd"]) == (None, None)


def test_unpriced_model_costs_nothing() -> None:
    """A model with no price set costs 0; GEMINI_MODEL falls back to the GEMINI_* pair."""
    assert llm_usage.model_prices(PRICES, "other-model") == (0.0, 0.0)
    assert llm_usage.model_prices(PRICES, "gemini-main") == (1.0, 2.0)
    assert llm_usage.model_prices(PRICES, "models/gemini-small") == (1.5, 9.0)


def test_stage_is_reset_after_the_block() -> None:
    """Calls after a labeled block are not labeled with it."""
    with llm_usage.llm_stage("rewrite"):
        assert llm_usage.current_stage() == "rewrite"
    assert llm_usage.current_stage() == "other"


def test_router_call_logs_its_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """The TypeSafe router reports usage on its response; it is logged under the route stage."""
    calls: list[tuple] = []
    monkeypatch.setattr(classifier, "record_call", lambda *args: calls.append(args))
    response = RouteAnswers(
        model="jev-latest", usage=Usage(input_tokens=300, output_tokens=12),
        query_type=ChoiceAnswer(choice="hybrid", confidence=0.9, probabilities={"hybrid": 0.9}),
    )
    client = SimpleNamespace(system_one=lambda **kwargs: response)
    classifier.classify_question(client, "jev-latest", "Q?", [], [SimpleNamespace(filename="a")])
    assert calls[0][:4] == ("route", "jev-latest", 300, 12)


def test_install_adds_one_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installing twice adds the handler to the root dispatcher once."""
    added: list[Any] = []
    monkeypatch.setattr(llm_usage, "_installed", False)
    monkeypatch.setattr(
        llm_usage, "get_dispatcher",
        lambda: SimpleNamespace(add_event_handler=lambda handler: added.append(handler)),
    )
    llm_usage.install_usage_logging()
    llm_usage.install_usage_logging()
    assert len(added) == 1


def test_stream_text_labels_the_call_and_skips_empty_pieces() -> None:
    """The stream is created under the stage, and empty deltas are dropped."""
    seen: list[str] = []

    class FakeLlm:
        """Record the stage active when the stream is created."""

        def stream_complete(self, prompt: str) -> Any:
            """Return three pieces, one of them empty."""
            seen.append(llm_usage.current_stage())
            return iter([SimpleNamespace(delta="a"), SimpleNamespace(delta=""),
                         SimpleNamespace(delta="b")])

    llm: Any = FakeLlm()
    pieces = list(llm_usage.stream_text(llm, "prompt", "plan_synthesis"))
    assert pieces == ["a", "b"]
    assert seen == ["plan_synthesis"]
    assert llm_usage.current_stage() == llm_usage.DEFAULT_STAGE
