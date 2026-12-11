"""Gemini models per stage, on Vertex or AI Studio. No provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import SecretStr

from agents.llm import factory
from app.config import gemini
from app.config.settings import Settings
from app.rag.providers import llm
from app.schema.models import QueryPlan


def _settings(**values: Any) -> Settings:
    """Settings with a project and no API key, plus the given values."""
    base: dict[str, Any] = {
        "google_cloud_project": "proj",
        "gemini_api_key": SecretStr(""),
    }
    return Settings(**{**base, **values})


class _AsyncChatRecorder:
    """Records the keyword arguments of an async chat call."""

    async def achat(self, messages: object, **kwargs: object) -> SimpleNamespace:
        """Keep the kwargs and return an empty JSON reply."""
        self.kwargs = kwargs
        return SimpleNamespace(message=SimpleNamespace(content="{}"))


@pytest.mark.anyio
async def test_ajson_chat_sends_the_schema_as_a_gemini_config() -> None:
    """The async twin sends the Pydantic schema the same way."""
    gemini = _AsyncChatRecorder()
    assert await llm.ajson_chat(gemini, "plan", QueryPlan) == "{}"  # type: ignore[arg-type]
    config = gemini.kwargs["generation_config"]
    assert config == {"response_mime_type": "application/json", "response_schema": QueryPlan}


def test_gemini_calls_carry_the_sdk_retry_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_llm gives the SDK the attempts, delays, and statuses from settings."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(gemini, "GoogleGenAI", lambda **kwargs: seen.update(kwargs))
    settings = Settings(
        _env_file=None, GEMINI_API_KEY=SecretStr("key"), GEMINI_VERTEX=False,
        GENERATION_RETRY_ATTEMPTS=4, GENERATION_RETRY_BASE_S=2.0, GENERATION_RETRY_MAX_S=16.0,
    )
    llm.build_llm(settings)
    options = seen["http_options"].retry_options
    assert (options.attempts, options.initial_delay, options.max_delay) == (4, 2.0, 16.0)
    assert options.http_status_codes == [429, 500, 502, 503, 504]


def test_gemini_builder_is_shared_and_reports_a_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agents add their output cap through build_gemini; no key or project is an error, and
    the RAG turns that error into HTTP 503."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(gemini, "GoogleGenAI", lambda **kwargs: seen.update(kwargs))
    factory._gemini(_settings(AGENT_MAX_OUTPUT_TOKENS=321), "small")
    assert seen["model"] == "small"
    assert seen["generation_config"].max_output_tokens == 321
    assert seen["vertexai_config"]["project"] == "proj"
    empty = Settings(_env_file=None, GEMINI_API_KEY=SecretStr(""), GOOGLE_CLOUD_PROJECT="")
    with pytest.raises(gemini.ModelNotConfiguredError):
        factory._gemini(empty, "small")
    with pytest.raises(HTTPException) as caught:
        llm.build_llm(empty)
    assert caught.value.status_code == 503
