"""Model providers per stage: Gemini on Vertex or AI Studio, and OpenRouter. No provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from llama_index.llms.openrouter import OpenRouter
from pydantic import SecretStr

from app.config.settings import Settings
from app.rag.providers import llm
from app.schema.models import QueryPlan

QWEN = "openrouter/qwen/qwen3-next-80b-a3b-instruct"


def _settings(**values: Any) -> Settings:
    """Settings with an OpenRouter key and a project, plus the given values."""
    base: dict[str, Any] = {
        "openrouter_api_key": SecretStr("or-test"),
        "google_cloud_project": "proj",
        "gemini_api_key": SecretStr(""),
    }
    return Settings(**{**base, **values})


def test_an_openrouter_name_builds_an_openrouter_model() -> None:
    """The prefix picks OpenRouter; replies are not cut at 256 tokens; hosts must keep no data."""
    model = llm.build_stage_llm(_settings(openrouter_max_tokens=2048), QWEN, "low")
    assert isinstance(model, OpenRouter)
    assert (model.model, model.max_tokens) == ("qwen/qwen3-next-80b-a3b-instruct", 2048)
    provider = model.additional_kwargs["extra_body"]["provider"]
    assert provider == {"require_parameters": True, "data_collection": "deny"}


def test_openrouter_without_a_key_is_a_clear_503() -> None:
    """A missing key fails before any request, with the setting to fix."""
    with pytest.raises(HTTPException) as caught:
        llm.build_stage_llm(_settings(openrouter_api_key=SecretStr("")), QWEN, None)
    assert caught.value.status_code == 503
    assert "OPENROUTER_API_KEY" in str(caught.value.detail)


def test_each_stage_model_overrides_plan_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage's own model wins; an empty one falls back to PLAN_MODEL (Gemini)."""
    built: list[Any] = []
    monkeypatch.setattr(llm, "build_llm", lambda settings, **kwargs: built.append(kwargs))
    settings = _settings(plan_model="gemini-lite", table_sql_model=QWEN)
    assert isinstance(llm.build_plan_llm(settings, "low", settings.table_sql_model), OpenRouter)
    llm.build_plan_llm(settings, "minimal", settings.plan_synthesis_model)
    assert built == [{"model": "gemini-lite", "thinking_level": "minimal"}]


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


def test_json_chat_asks_each_provider_in_its_own_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini gets a response schema; OpenRouter models get an OpenAI json_schema format."""
    other = _ChatRecorder()
    assert llm.json_chat(other, "plan", QueryPlan) == "{}"  # type: ignore[arg-type]
    schema = other.kwargs["response_format"]["json_schema"]
    assert (schema["name"], "steps" in schema["schema"]["properties"]) == ("QueryPlan", True)

    class Gemini(_ChatRecorder):
        """Stands in for the Gemini client class."""

    monkeypatch.setattr(llm, "GoogleGenAI", Gemini)
    gemini = Gemini()
    llm.json_chat(gemini, "plan", QueryPlan)  # type: ignore[arg-type]
    assert gemini.kwargs["generation_config"]["response_schema"] is QueryPlan


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"usage": {"prompt_tokens": 120, "completion_tokens": 30}}, (120, 30)),
        (SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2)), (5, 2)),
        (
            {"usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 4,
                                "thoughts_token_count": 6}},
            (10, 10),
        ),
        (SimpleNamespace(usage=None), None),
    ],
)
def test_token_usage_reads_gemini_and_openai_responses(raw: Any, expected: Any) -> None:
    """OpenRouter (OpenAI-style) usage is logged like Gemini's; no usage gives None."""
    assert llm.token_usage(raw) == expected
