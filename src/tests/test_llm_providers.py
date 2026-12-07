"""Gemini models per stage, on Vertex or AI Studio. No provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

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


def test_each_stage_model_overrides_plan_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage's own model wins; an empty one falls back to PLAN_MODEL."""
    built: list[Any] = []
    monkeypatch.setattr(llm, "build_llm", lambda settings, **kwargs: built.append(kwargs))
    settings = _settings(plan_model="gemini-lite", table_sql_model="gemini-pro")
    llm.build_plan_llm(settings, "low", settings.table_sql_model, 90_000)
    llm.build_plan_llm(settings, "minimal", settings.plan_synthesis_model)
    assert built == [
        {"model": "gemini-pro", "thinking_level": "low", "timeout_ms": 90_000},
        {"model": "gemini-lite", "thinking_level": "minimal", "timeout_ms": 60_000},
    ]


def test_stage_timeouts_default_to_sixty_seconds() -> None:
    """Planner, table SQL, and synthesis calls get 60 s, not the 30 s generation default."""
    settings = _settings()
    assert settings.plan_timeout_ms == 60_000
    assert settings.table_sql_model_timeout_ms == 60_000
    assert settings.synthesis_timeout_ms == 60_000


class _FakeGemini:
    """Records how a Gemini client was built."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.mark.parametrize(
    ("vertex", "key", "uses_vertex"),
    [(True, "aistudio-key", True), (False, "aistudio-key", False), (False, "", True)],
)
def test_gemini_goes_to_vertex_when_asked_or_without_a_key(
    monkeypatch: pytest.MonkeyPatch, vertex: bool, key: str, uses_vertex: bool
) -> None:
    """GEMINI_VERTEX sends Gemini to Vertex in the project even when an API key is set."""
    monkeypatch.setattr(llm, "GoogleGenAI", _FakeGemini)
    settings = _settings(gemini_vertex=vertex, gemini_api_key=SecretStr(key))
    client: Any = llm.build_llm(settings)
    assert ("vertexai_config" in client.kwargs) is uses_vertex
    assert ("api_key" in client.kwargs) is not uses_vertex


class _ChatRecorder:
    """Returns '{}' from chat and records the options."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def chat(self, messages: list[Any], **kwargs: Any) -> Any:
        """Record the options."""
        self.kwargs = kwargs
        return SimpleNamespace(message=SimpleNamespace(content="{}"))


def test_json_chat_sends_the_schema_as_a_gemini_config() -> None:
    """The Pydantic schema goes to Gemini as a JSON response schema."""
    gemini = _ChatRecorder()
    assert llm.json_chat(gemini, "plan", QueryPlan) == "{}"  # type: ignore[arg-type]
    config = gemini.kwargs["generation_config"]
    assert config == {"response_mime_type": "application/json", "response_schema": QueryPlan}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"usage": {"prompt_tokens": 120, "completion_tokens": 30}}, (120, 30)),
        (SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2)), (5, 2)),
        (
            {
                "usage_metadata": {
                    "prompt_token_count": 10, "candidates_token_count": 4,
                    "thoughts_token_count": 6,
                }
            },
            (10, 10),
        ),
        (SimpleNamespace(usage=None), None),
    ],
)
def test_token_usage_reads_gemini_and_openai_responses(raw: Any, expected: Any) -> None:
    """OpenRouter (OpenAI-style) usage is logged like Gemini's; no usage gives None."""
    assert llm.token_usage(raw) == expected
