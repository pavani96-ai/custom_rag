"""Tests for prompt-cache accounting: cached tokens are read from usage and priced at a discount."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.observability import llm_usage
from app.rag.providers.llm import cached_input_tokens


def test_cached_tokens_are_read_from_gemini_usage() -> None:
    """usage_metadata.cached_content_token_count is the cached share; missing means 0."""
    raw = SimpleNamespace(usage_metadata=SimpleNamespace(cached_content_token_count=800))
    assert cached_input_tokens(raw) == 800
    assert cached_input_tokens(SimpleNamespace(usage_metadata=SimpleNamespace())) == 0
    assert cached_input_tokens(None) == 0


def test_cached_input_is_billed_at_the_discount(monkeypatch: pytest.MonkeyPatch) -> None:
    """1,000 input tokens with 800 cached cost 200 + 80 token-prices at a 0.1 factor."""
    costs: list[float] = []
    monkeypatch.setattr(llm_usage, "model_prices", lambda settings, model: (1_000_000.0, 0.0))
    monkeypatch.setattr(
        llm_usage,
        "record_llm_usage",
        lambda *args: costs.append(args[-1]),  # type: ignore[arg-type]
    )
    llm_usage.record_call("answer", "gemini-x", 1000, 0, None, cached_tokens=800)
    llm_usage.record_call("answer", "gemini-x", 1000, 0, None)
    assert costs == [pytest.approx(280.0), pytest.approx(1000.0)]


def test_the_question_comes_last_in_the_answer_prompt() -> None:
    """Passages first, question last, so a repeated passage block is a shared cacheable prefix."""
    import json

    from app.api.answer_pipeline import _question_payload

    keys: Any = list(json.loads(_question_payload("q", [])).keys())
    assert keys == ["passages", "question"]
