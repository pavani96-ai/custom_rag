"""Build the agents' Gemini models (Vertex AI or an API key), as the RAG does.

The agents may not import `app.rag`, so both go through `app.config.gemini.build_gemini`. Every
call thinks at `low` (owner, 2026-12-06).
"""

from google.genai import types
from llama_index.core.llms import LLM

from agents.llm.client import FallbackLlm, GeminiJson
from agents.llm.schemas import ResearchModels
from app.config.gemini import build_gemini
from app.config.settings import Settings


def build_models(settings: Settings) -> ResearchModels:
    """Return the grader model (small) and the answer model for the research loop.

    With MODEL_FALLBACK each one falls back to the other when the provider is out.
    """
    grader = settings.agent_grader_model or settings.gemini_summary_model
    writer = settings.agent_answer_model or settings.gemini_model
    small = GeminiJson(_gemini(settings, grader), grader, settings)
    large = GeminiJson(_gemini(settings, writer), writer, settings)
    if settings.model_fallback and grader != writer:
        return ResearchModels(FallbackLlm(small, large), FallbackLlm(large, small))
    return ResearchModels(small, large)


def _gemini(settings: Settings, model: str) -> LLM:
    """Return a Gemini chat model with the output cap and thinking level set."""
    config = types.GenerateContentConfig(
        max_output_tokens=settings.agent_max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    return build_gemini(settings, model, config)
