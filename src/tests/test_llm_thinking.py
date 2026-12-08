"""Tests for the Gemini thinking level of each model call. No provider calls."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from llama_index.core.llms import MockLLM
from pydantic import ValidationError
from route_patches import patch_routes

from app.api import answer_pipeline
from app.config.settings import Settings
from app.rag.providers import llm
from app.rag.routing import rewriter
from app.rag.services import sql_pipeline, summary_pipeline


def test_thinking_config_sets_the_level() -> None:
    """A level becomes the upper-case thinking level in the generation config."""
    config = llm.thinking_config("low")
    assert config is not None
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == "LOW"


def test_no_level_keeps_the_model_default() -> None:
    """Without a level there is no generation config, so the model default applies."""
    assert llm.thinking_config(None) is None


def test_plan_llm_uses_plan_model_and_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_plan_llm passes PLAN_MODEL and the level; an empty PLAN_MODEL means the default."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(llm, "build_llm", lambda settings, **kwargs: calls.append(kwargs))
    llm.build_plan_llm(Settings(plan_model="gemini-lite"), "minimal")
    llm.build_plan_llm(Settings(plan_model=""), "low")
    assert calls == [
        {"model": "gemini-lite", "thinking_level": "minimal", "timeout_ms": 60_000},
        {"model": None, "thinking_level": "low", "timeout_ms": 60_000},
    ]


def test_unknown_thinking_level_is_rejected() -> None:
    """Only minimal, low, medium, and high are accepted."""
    with pytest.raises(ValidationError):
        Settings(plan_thinking_level="extreme")  # type: ignore[arg-type]


def test_call_thinking_levels_default_to_fast_settings() -> None:
    """Every Gemini call thinks at the low level by default."""
    settings = Settings()
    assert settings.answer_thinking_level == "low"
    assert settings.summary_thinking_level == "low"
    assert settings.rewrite_thinking_level == "low"
    assert settings.table_sql_thinking_level == "low"


def test_answer_model_uses_the_answer_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The /ask and chat answer model is built with ANSWER_THINKING_LEVEL."""
    calls: list[dict[str, Any]] = []
    patch_routes(monkeypatch, "build_llm", lambda settings, **kwargs: calls.append(kwargs)
    )
    answer_pipeline._answer_llm(Settings(answer_thinking_level="low"))
    assert calls == [{"thinking_level": "low"}]


def test_summary_model_uses_the_summary_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The summary engine's model is built with SUMMARY_THINKING_LEVEL."""
    calls: list[dict[str, Any]] = []

    def build(settings: Settings, **kwargs: Any) -> MockLLM:
        """Record the arguments and return a fake model."""
        calls.append(kwargs)
        return MockLLM()

    monkeypatch.setattr(summary_pipeline, "build_llm", build)
    settings = Settings(summary_thinking_level="medium", SUMMARY_ANSWER_TIMEOUT_MS=90_000)
    summary_pipeline.answer_summary(settings, "q", ["text"])
    assert calls == [
        {"model": settings.gemini_model, "thinking_level": "medium", "timeout_ms": 90_000}
    ]


def test_rewrite_model_uses_the_rewrite_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The follow-up rewrite model is built with REWRITE_THINKING_LEVEL."""
    calls: list[tuple] = []
    reply = SimpleNamespace(message=SimpleNamespace(content="Q?"))

    def build(*args: Any) -> Mock:
        """Record the arguments and return a fake chat model."""
        calls.append(args[1:])
        return Mock(chat=Mock(return_value=reply))

    monkeypatch.setattr(rewriter, "build_llm", build)
    rewriter._ask_model(Settings(gemini_summary_model="small", rewrite_thinking_level="low"), "{}")
    assert calls == [("small", "low")]


def test_table_sql_uses_the_table_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SQL-writing model is built with TABLE_SQL_THINKING_LEVEL."""
    levels: list[str] = []
    patch_routes(monkeypatch, "build_plan_llm", lambda settings, level, *rest: levels.append(level)
    )
    patch_routes(monkeypatch, "answer_from_dataset", lambda **kwargs: None)
    settings = Settings(table_sql_thinking_level="minimal")
    sql_pipeline.table_text(settings, Mock(), uuid4(), "orders", "How many?")
    assert levels == ["minimal"]
