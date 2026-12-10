"""Tests for per-call token and cost logging. Events are built by hand; no provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    MessageRole,
)
from llama_index.core.instrumentation.events.llm import (
    LLMChatEndEvent,
    LLMChatStartEvent,
)

from app.config.settings import Settings
from app.observability import metrics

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
    monkeypatch.setattr(metrics, "get_settings", lambda: PRICES)
    monkeypatch.setattr(
        metrics.logger, "info", lambda event, **fields: lines.append({"event": event, **fields})
    )
    monkeypatch.setattr(metrics, "record_llm_usage", lambda *args: None)
    return lines


def chat_call(handler: metrics.UsageEventHandler, span: str, model: str, raw: Any) -> None:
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
    with metrics.llm_stage("planner"):
        chat_call(metrics.UsageEventHandler(), "s1", "models/gemini-small", USAGE)
    assert len(lines) == 1
    line = lines[0]
    assert (line["event"], line["stage"], line["model"]) == ("llm_usage", "planner", "gemini-small")
    assert (line["input_tokens"], line["output_tokens"]) == (1000, 150)
    assert line["cost_usd"] == pytest.approx((1000 * 1.5 + 150 * 9.0) / 1_000_000)
    assert line["duration_ms"] >= 0


@pytest.mark.anyio
async def test_astream_text_labels_the_call_and_skips_empty_pieces() -> None:
    """The async stream is created under the stage, and empty deltas are dropped."""
    seen: list[str] = []

    async def pieces_gen() -> Any:
        """Yield three pieces, one of them empty."""
        for delta in ("a", "", "b"):
            yield SimpleNamespace(delta=delta)

    class FakeLlm:
        """Record the stage active when the stream is created."""

        async def astream_complete(self, prompt: str) -> Any:
            """Return an async stream of three pieces."""
            seen.append(metrics.current_stage())
            return pieces_gen()

    llm: Any = FakeLlm()
    pieces = [piece async for piece in metrics.astream_text(llm, "prompt", "plan_synthesis")]
    assert pieces == ["a", "b"]
    assert seen == ["plan_synthesis"]
    assert metrics.current_stage() == metrics.DEFAULT_STAGE
