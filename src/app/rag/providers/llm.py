"""Gemini chat model built through LlamaIndex. Used by /ask and by the chat stream."""

from fastapi import HTTPException
from google.genai import types
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI
from pydantic import PrivateAttr

from app.config.settings import Settings, ThinkingLevel
from app.observability.metrics import record_llm_usage
from app.rag.providers.embedder import Embedder


def build_llm(
    settings: Settings, model: str | None = None, thinking_level: ThinkingLevel | None = None
) -> GoogleGenAI:
    """Return a Gemini chat model: the answer model by default, or the named model.

    A thinking level limits how long the model reasons before answering; None keeps the model's
    default. Uses the API key when one is set, otherwise Vertex AI when a project is set.
    """
    name = model or settings.gemini_model
    options = types.HttpOptions(api_version="v1", timeout=settings.generation_timeout_ms)
    config = thinking_config(thinking_level)
    if key := settings.gemini_api_key.get_secret_value().strip():
        return GoogleGenAI(
            model=name, api_key=key, http_options=options, generation_config=config
        )
    if settings.google_cloud_project:
        return GoogleGenAI(
            model=name,
            vertexai_config={
                "project": settings.google_cloud_project,
                "location": settings.google_cloud_location,
            },
            http_options=options,
            generation_config=config,
        )
    raise HTTPException(
        status_code=503,
        detail="Set GEMINI_API_KEY for local development or configure Vertex AI credentials.",
    )


def thinking_config(level: ThinkingLevel | None) -> types.GenerateContentConfig | None:
    """Return a generation config with the thinking level, or None to keep the default."""
    if level is None:
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level.upper())
    )


def build_plan_llm(settings: Settings, thinking_level: ThinkingLevel) -> GoogleGenAI:
    """Return the model for plan-and-execute calls (plan, value extraction, final answer)."""
    return build_llm(settings, model=settings.plan_model or None, thinking_level=thinking_level)


def token_usage(raw: object) -> tuple[int, int] | None:
    """Return (input, output) tokens from a Gemini response, or None when it reports none."""
    usage = getattr(raw, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return input_tokens, output_tokens
    return None


def record_response_usage(model: str, raw: object) -> None:
    """Count the tokens one Gemini response used, if the response reports them."""
    usage = token_usage(raw)
    if usage is not None:
        record_llm_usage(model, *usage)


def complete_text(settings: Settings, system: str, user: str) -> str:
    """Return the plain-text reply of the answer model for one system and one user message."""
    response = build_llm(settings).chat(make_messages(system, user))
    return response.message.content or ""


def make_messages(system: str, user: str) -> list[ChatMessage]:
    """Build a system message followed by one user message."""
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=system),
        ChatMessage(role=MessageRole.USER, content=user),
    ]


class JinaLlamaEmbedding(BaseEmbedding):
    """Embed index writes with the passage embedder and queries with the query embedder."""

    _index_embedder: Embedder = PrivateAttr()
    _query_embedder: Embedder = PrivateAttr()

    def __init__(self, index_embedder: Embedder, query_embedder: Embedder, batch_size: int) -> None:
        """Keep both embedders. Batches are sized to match our provider calls."""
        super().__init__(embed_batch_size=batch_size, model_name="jina-embeddings-v5")
        self._index_embedder = index_embedder
        self._query_embedder = query_embedder

    def _get_query_embedding(self, query: str) -> list[float]:
        """Embed one question with the query task."""
        return self._query_embedder.embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        """Async callers use the same synchronous provider call."""
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        """Embed one chunk with the passage task."""
        return self._index_embedder.embed([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of chunks with the passage task."""
        return self._index_embedder.embed(texts)
