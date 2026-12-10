"""Gemini chat models (AI Studio or Vertex AI) built through LlamaIndex.

Used by /ask and by the chat stream.
"""

import aiohttp
import httpx
from fastapi import HTTPException
from google.auth.exceptions import GoogleAuthError
from google.genai import errors, types
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.llms.google_genai import GoogleGenAI
from pydantic import BaseModel, PrivateAttr

from app.config.settings import Settings, ThinkingLevel
from app.rag.providers.embedder import Embedder
from app.utils.retry import RETRY_STATUS

# What a Gemini call can raise: an API error, a credentials error, or a transport failure. The
# async client (aiohttp) reports a call past its timeout as a plain TimeoutError.
GENERATION_ERRORS = (
    errors.APIError, GoogleAuthError, httpx.RequestError, aiohttp.ClientError, TimeoutError,
)


def build_llm(
    settings: Settings, model: str | None = None, thinking_level: ThinkingLevel = "low",
    timeout_ms: int | None = None,
) -> GoogleGenAI:
    """Return a Gemini chat model: the answer model by default, or the named model.

    A thinking level limits how long the model reasons before answering; every call defaults to
    low (owner's decision, 2026-12-06). Uses Vertex AI when GEMINI_VERTEX is true or no API key
    is set (a project is then required), otherwise the API key (Google AI Studio). timeout_ms
    overrides GENERATION_TIMEOUT_MS (Vertex also enforces it on its side, as a 504). The SDK
    retries a passing failure (GENERATION_RETRY_ATTEMPTS in all), so no call site loops.
    """
    name = model or settings.gemini_model
    timeout = timeout_ms or settings.generation_timeout_ms
    options = types.HttpOptions(
        api_version="v1", timeout=timeout, retry_options=_retry_options(settings)
    )
    config = thinking_config(thinking_level)
    key = settings.gemini_api_key.get_secret_value().strip()
    if key and not settings.gemini_vertex:
        return GoogleGenAI(model=name, api_key=key, http_options=options, generation_config=config)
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


def _retry_options(settings: Settings) -> types.HttpRetryOptions:
    """Return the SDK retry rule for a Gemini call: the same statuses as app.utils.retry."""
    return types.HttpRetryOptions(
        attempts=settings.generation_retry_attempts, initial_delay=settings.generation_retry_base_s,
        max_delay=settings.generation_retry_max_s, http_status_codes=sorted(RETRY_STATUS),
    )


def thinking_config(level: ThinkingLevel | None) -> types.GenerateContentConfig | None:
    """Return a generation config with the thinking level, or None to keep the default."""
    if level is None:
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level.upper())
    )


def build_plan_llm(
    settings: Settings, thinking_level: ThinkingLevel, stage_model: str = "",
    timeout_ms: int | None = None,
) -> LLM:
    """Return the model for a plan-and-execute call: the stage's own model, else PLAN_MODEL.

    Both empty means GEMINI_MODEL. timeout_ms is the stage's timeout; None means
    PLAN_TIMEOUT_MS.
    """
    model = stage_model or settings.plan_model or None
    timeout = timeout_ms or settings.plan_timeout_ms
    return build_llm(settings, model=model, thinking_level=thinking_level, timeout_ms=timeout)


def json_chat(llm: LLM, prompt: str, schema: type[BaseModel]) -> str:
    """Ask for a JSON reply that matches the schema and return its text.

    Gemini takes the schema as a generation config. The call goes through chat, so token usage
    is logged as for every call.
    """
    messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
    config = {"response_mime_type": "application/json", "response_schema": schema}
    response = llm.chat(messages, generation_config=config)
    return str(response.message.content or "")


async def ajson_chat(llm: LLM, prompt: str, schema: type[BaseModel]) -> str:
    """Async twin of json_chat: ask for a JSON reply that matches the schema, return its text."""
    messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
    config = {"response_mime_type": "application/json", "response_schema": schema}
    response = await llm.achat(messages, generation_config=config)
    return str(response.message.content or "")


def token_usage(raw: object) -> tuple[int, int] | None:
    """Return (input, output) tokens from a model response, or None when it reports none.

    raw is what LlamaIndex keeps as `.raw`: a Gemini response or dict (usage_metadata), or an
    OpenAI-style response (usage), as the offline eval judge returns.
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


def make_messages(system: str, user: str) -> list[ChatMessage]:
    """Build a system message followed by one user message."""
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=system),
        ChatMessage(role=MessageRole.USER, content=user),
    ]


class VertexLlamaEmbedding(BaseEmbedding):
    """Embed index writes with the passage embedder and queries with the query embedder."""

    _index_embedder: Embedder = PrivateAttr()
    _query_embedder: Embedder = PrivateAttr()

    def __init__(
        self, index_embedder: Embedder, query_embedder: Embedder, batch_size: int,
        model_name: str,
    ) -> None:
        """Keep both embedders. Batches are sized to match our provider calls; model_name is
        the label LlamaIndex reports (EMBEDDING_MODEL)."""
        super().__init__(embed_batch_size=batch_size, model_name=model_name)
        self._index_embedder = index_embedder
        self._query_embedder = query_embedder

    def _get_query_embedding(self, query: str) -> list[float]:
        """Embed one question with the query task."""
        return self._query_embedder.embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        """Embed one question with the query task without blocking the event loop."""
        return (await self._query_embedder.aembed([query]))[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        """Embed one chunk with the passage task."""
        return self._index_embedder.embed([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of chunks with the passage task."""
        return self._index_embedder.embed(texts)
