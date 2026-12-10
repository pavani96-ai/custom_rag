"""Build the agents' Gemini models (Vertex AI or an API key), as the RAG does.

The agents may not import `app.rag`, so the small selection logic is repeated here instead of
reusing `build_llm`. Every call thinks at `low` (owner, 2026-12-06).
"""

from dataclasses import dataclass

from google.genai import types
from llama_index.core.llms import LLM
from llama_index.llms.google_genai import GoogleGenAI

from agents.llm.client import AgentLlm, GeminiJson
from app.config.settings import Settings


class ModelNotConfiguredError(Exception):
    """Neither a Gemini API key nor a Vertex AI project is set."""


@dataclass(frozen=True)
class ResearchModels:
    """The two models of the graded loop: a small one to grade and rewrite, one to answer."""

    grader: AgentLlm
    writer: AgentLlm


def build_models(settings: Settings) -> ResearchModels:
    """Return the grader model (small) and the answer model for the research loop."""
    grader = settings.agent_grader_model or settings.gemini_summary_model
    writer = settings.agent_answer_model or settings.gemini_model
    return ResearchModels(
        GeminiJson(_gemini(settings, grader), grader, settings),
        GeminiJson(_gemini(settings, writer), writer, settings),
    )


def _gemini(settings: Settings, model: str) -> LLM:
    """Return a Gemini chat model with the output cap, thinking level, and timeout set."""
    retry = types.HttpRetryOptions(
        attempts=settings.generation_retry_attempts, initial_delay=settings.generation_retry_base_s,
        max_delay=settings.generation_retry_max_s, http_status_codes=[429, 500, 502, 503, 504],
    )
    options = types.HttpOptions(
        api_version="v1", timeout=settings.generation_timeout_ms, retry_options=retry
    )
    config = types.GenerateContentConfig(
        max_output_tokens=settings.agent_max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
        return GoogleGenAI(model=model, api_key=key, http_options=options, generation_config=config)
    if settings.google_cloud_project:
        vertex = {
            "project": settings.google_cloud_project, "location": settings.google_cloud_location,
        }
        return GoogleGenAI(
            model=model, vertexai_config=vertex, http_options=options, generation_config=config
        )
    raise ModelNotConfiguredError(
        "Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials, or GEMINI_API_KEY."
    )
