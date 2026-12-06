"""Chat models built through LlamaIndex: Gemini (AI Studio or Vertex AI) and OpenRouter models.

Used by /ask and by the chat stream. A stage's model name picks the provider: a plain name is
Gemini, "openrouter/<model>" is OpenRouter.
"""

from typing import Any

from fastapi import HTTPException
from google.genai import types
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.openrouter import OpenRouter
from pydantic import BaseModel, PrivateAttr

from app.config.settings import Settings, ThinkingLevel
from app.rag.providers.embedder import Embedder

OPENROUTER_PREFIX = "openrouter/"
# Route only to hosts that honour every request parameter (the JSON schema) and that do not
# keep or train on prompts. Streamed calls also report token usage in their last chunk.
OPENROUTER_REQUEST = {
    "extra_body": {"provider": {"require_parameters": True, "data_collection": "deny"}},
    "stream_options": {"include_usage": True},
}
OPENROUTER_RETRIES = 2


def build_llm(
    settings: Settings,
    model: str | None = None,
    thinking_level: ThinkingLevel = "low",
    timeout_ms: int | None = None,
) -> GoogleGenAI:
    """Return a Gemini chat model: the answer model by default, or the named model.

    A thinking level limits how long the model reasons before answering; every call defaults to
    low (owner's decision, 2026-12-06). Uses Vertex AI when GEMINI_VERTEX is true or no API key
    is set (a project is then required), otherwise the API key (Google AI Studio). timeout_ms
    overrides GENERATION_TIMEOUT_MS (Vertex also enforces it on its side, as a 504).
    """
    name = model or settings.gemini_model
    timeout = timeout_ms or settings.generation_timeout_ms
    options = types.HttpOptions(api_version="v1", timeout=timeout)
    config = thinking_config(thinking_level)
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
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
        detail="Set GOOGLE_CLOUD_PROJECT and Vertex AI credentials, or GEMINI_API_KEY.",
    )


def build_openrouter_llm(settings: Settings, model: str) -> OpenRouter:
    """Return an OpenRouter chat model. Raises 503 when OPENROUTER_API_KEY is not set."""
    key = settings.openrouter_api_key.get_secret_value().strip()
    if not key:
        raise HTTPException(
            status_code=503, detail="Set OPENROUTER_API_KEY to use OpenRouter models."
        )
    return OpenRouter(
        model=model,
        api_key=key,
        api_base=settings.openrouter_base_url,
        max_tokens=settings.openrouter_max_tokens,
        max_retries=OPENROUTER_RETRIES,
        timeout=settings.generation_timeout_ms / 1000,
        additional_kwargs=OPENROUTER_REQUEST,
    )


def build_stage_llm(settings: Settings, model: str, thinking_level: ThinkingLevel | None) -> LLM:
    """Return the model a stage names: OpenRouter for "openrouter/<model>", else Gemini.

    An empty name is GEMINI_MODEL. The thinking level applies to Gemini only.
    """
    if model.startswith(OPENROUTER_PREFIX):
        return build_openrouter_llm(settings, model.removeprefix(OPENROUTER_PREFIX))
    return build_llm(settings, model=model or None, thinking_level=thinking_level)


def thinking_config(level: ThinkingLevel | None) -> types.GenerateContentConfig | None:
    """Return a generation config with the thinking level, or None to keep the default."""
    if level is None:
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level.upper())
    )


def build_plan_llm(
    settings: Settings, thinking_level: ThinkingLevel, stage_model: str = ""
) -> LLM:
    """Return the model for a plan-and-execute call: the stage's own model, else PLAN_MODEL."""
    return build_stage_llm(settings, stage_model or settings.plan_model, thinking_level)


def json_chat(llm: LLM, prompt: str, schema: type[BaseModel]) -> str:
    """Ask for a JSON reply that matches the schema and return its text.

    Gemini takes the schema as a generation config; OpenRouter models take an OpenAI-style
    response_format. Both go through chat, so token usage is logged as for every call.
    """
    messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
    if isinstance(llm, GoogleGenAI):
        config = {"response_mime_type": "application/json", "response_schema": schema}
        response = llm.chat(messages, generation_config=config)
    else:
        response = llm.chat(messages, response_format=json_schema_format(schema))
    return str(response.message.content or "")


def json_schema_format(schema: type[BaseModel]) -> dict[str, Any]:
    """Return the OpenAI-style response_format for a Pydantic model."""
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
    }


def token_usage(raw: object) -> tuple[int, int] | None:
    """Return (input, output) tokens from a model response, or None when it reports none.

    raw is what LlamaIndex keeps as `.raw`: a Gemini response or dict (usage_metadata), or an
    OpenAI-style response or stream chunk (usage), as OpenRouter returns.
    """
    gemini = _gemini_usage(_field(raw, "usage_metadata"))
    return gemini if gemini is not None else _openai_usage(_field(raw, "usage"))


def cached_input_tokens(raw: object) -> int:
    """Return how many input tokens Gemini served from its prompt cache (0 when none or unknown).

    Gemini caches a repeated prompt prefix by itself (implicit caching) and bills those tokens at
    a discount; the count is in usage_metadata.cached_content_token_count.
    """
    count = _field(_field(raw, "usage_metadata"), "cached_content_token_count")
    return count if isinstance(count, int) else 0


def _gemini_usage(usage: object) -> tuple[int, int] | None:
    """Gemini token counts. Thinking tokens are billed as output, so they count as output."""
    input_tokens = _field(usage, "prompt_token_count")
    output_tokens = _field(usage, "candidates_token_count")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    thinking = _field(usage, "thoughts_token_count")
    return input_tokens, output_tokens + (thinking if isinstance(thinking, int) else 0)


def _openai_usage(usage: object) -> tuple[int, int] | None:
    """OpenAI-style token counts; completion tokens already include any reasoning."""
    input_tokens = _field(usage, "prompt_tokens")
    output_tokens = _field(usage, "completion_tokens")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    return input_tokens, output_tokens


def _field(value: object, name: str) -> object:
    """Read a field from a dict or an object, or None when it is missing."""
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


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
