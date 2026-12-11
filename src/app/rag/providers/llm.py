"""Gemini chat models (AI Studio or Vertex AI) built through LlamaIndex.

Used by /ask and by the chat stream.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Any

import aiohttp
import httpx
from fastapi import HTTPException
from google.auth.exceptions import GoogleAuthError
from google.genai import errors, types
from llama_index.core.base.llms.types import (
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from pydantic import BaseModel, PrivateAttr

from app.config.gemini import ModelNotConfiguredError, build_gemini
from app.config.settings import Settings, ThinkingLevel
from app.observability.logs import get_logger
from app.rag.providers.embedder import Embedder
from app.utils.retry import retryable

logger = get_logger(__name__)

# What a Gemini call can raise: an API error, a credentials error, or a transport failure. The
# async client (aiohttp) reports a call past its timeout as a plain TimeoutError.
GENERATION_ERRORS = (
    errors.APIError, GoogleAuthError, httpx.RequestError, aiohttp.ClientError, TimeoutError,
)


# Built models by (settings id, model, thinking level, timeout, fallback); see `build_llm`.
_MODELS: dict[tuple[Any, ...], tuple[Settings, LLM]] = {}


def build_llm(
    settings: Settings, model: str | None = None, thinking_level: ThinkingLevel = "low",
    timeout_ms: int | None = None, fallback: bool = True,
) -> LLM:
    """Return a Gemini chat model: the answer model by default, or the named model.

    A thinking level limits how long the model reasons before answering; every call defaults to
    low (owner's decision, 2026-12-06). `build_gemini` picks Vertex AI or the API key and sets the
    retry rule; a model that is not configured is HTTP 503 here. timeout_ms overrides
    GENERATION_TIMEOUT_MS. With MODEL_FALLBACK (and `fallback=True`) the model asks the other
    model once when the provider is out: ingestion and the eval judge pass `fallback=False`
    (the worker retries its tasks, and judge grades must come from one model).

    The model is built once per settings object and arguments, then reused: the SDK asks Vertex
    for the model's metadata when a client is built, about 3 s each time (2026-12-11 measurement),
    and that blocking call stalls the event loop. A client keeps one HTTP session per event loop,
    so sharing it between requests is safe.
    """
    key = (id(settings), model, thinking_level, timeout_ms, fallback)
    cached = _MODELS.get(key)
    if cached is None:
        # The settings object is kept with the model so its id is never reused by another.
        built = _new_llm(settings, model, thinking_level, timeout_ms, fallback)
        cached = _MODELS[key] = (settings, built)
    return cached[1]


def _new_llm(
    settings: Settings, model: str | None, thinking_level: ThinkingLevel, timeout_ms: int | None,
    fallback: bool,
) -> LLM:
    """Build the Gemini model (and its fallback) that `build_llm` caches."""
    chosen = model or settings.gemini_model
    config = thinking_config(thinking_level)
    try:
        primary = build_gemini(settings, chosen, config, timeout_ms)
        other = fallback_model(settings, chosen) if fallback and settings.model_fallback else None
        if other is None:
            return primary
        return FallbackLLM(primary, build_gemini(settings, other, config, timeout_ms), chosen)
    except ModelNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def fallback_model(settings: Settings, model: str) -> str | None:
    """Return the model that backs `model` up: the small model for the answer model, else the
    answer model. None when they are the same model."""
    answer_model = settings.gemini_model
    other = settings.gemini_summary_model if model == answer_model else answer_model
    return None if other == model else other


class FallbackLLM(LLM):
    """A Gemini model that asks a second model once when the provider is out.

    "Out" is a passing failure that the SDK's own retries did not clear (429, 5xx, a timeout, a
    dropped connection); a bad request or a reply that does not fit is raised as it is. A stream
    falls back only when it fails before its first chunk. The wrapped models log their own
    `llm_usage`, so a fallback call is priced as the model that answered it.
    """

    _primary: LLM = PrivateAttr()
    _fallback: LLM = PrivateAttr()
    _name: str = PrivateAttr()

    def __init__(self, primary: LLM, fallback: LLM, name: str) -> None:
        """Keep both models; `name` is the primary's model name (for the log line)."""
        super().__init__()
        self._primary = primary
        self._fallback = fallback
        self._name = name

    @classmethod
    def class_name(cls) -> str:
        """Return the class name LlamaIndex shows."""
        return "FallbackLLM"

    @property
    def metadata(self) -> LLMMetadata:
        """Return the primary model's metadata (context window, chat model)."""
        return self._primary.metadata

    def _fell_back(self, error: Exception, call: str) -> bool:
        """Log and return True when the error is a provider outage the fallback may answer."""
        if not retryable(error):
            return False
        logger.warning("model_fallback", call=call, model=self._name, error=type(error).__name__)
        return True

    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with the primary, or the fallback after an outage."""
        try:
            return await self._primary.achat(messages, **kwargs)
        except Exception as exc:
            if not self._fell_back(exc, "achat"):
                raise
            return await self._fallback.achat(messages, **kwargs)

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Complete with the primary, or the fallback after an outage."""
        try:
            return await self._primary.acomplete(prompt, formatted=formatted, **kwargs)
        except Exception as exc:
            if not self._fell_back(exc, "acomplete"):
                raise
            return await self._fallback.acomplete(prompt, formatted=formatted, **kwargs)

    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> AsyncGenerator[ChatResponse, None]:
        """Stream from the primary; fall back only if it fails before its first chunk."""

        async def generate() -> AsyncGenerator[ChatResponse, None]:
            """Yield the primary's chunks, or the fallback's when none had been sent."""
            started = False
            try:
                async for chunk in await self._primary.astream_chat(messages, **kwargs):
                    started = True
                    yield chunk
                return
            except Exception as exc:
                if started or not self._fell_back(exc, "astream_chat"):
                    raise
            async for chunk in await self._fallback.astream_chat(messages, **kwargs):
                yield chunk

        return generate()

    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> AsyncGenerator[CompletionResponse, None]:
        """Stream a completion from the primary; fall back only before its first chunk."""

        async def generate() -> AsyncGenerator[CompletionResponse, None]:
            """Yield the primary's chunks, or the fallback's when none had been sent."""
            started = False
            try:
                stream = await self._primary.astream_complete(prompt, formatted=formatted, **kwargs)
                async for chunk in stream:
                    started = True
                    yield chunk
                return
            except Exception as exc:
                if started or not self._fell_back(exc, "astream_complete"):
                    raise
            stream = await self._fallback.astream_complete(prompt, formatted=formatted, **kwargs)
            async for chunk in stream:
                yield chunk

        return generate()

    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with the primary, or the fallback after an outage (the worker's sync path)."""
        try:
            return self._primary.chat(messages, **kwargs)
        except Exception as exc:
            if not self._fell_back(exc, "chat"):
                raise
            return self._fallback.chat(messages, **kwargs)

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        """Complete with the primary, or the fallback after an outage (the worker's sync path)."""
        try:
            return self._primary.complete(prompt, formatted=formatted, **kwargs)
        except Exception as exc:
            if not self._fell_back(exc, "complete"):
                raise
            return self._fallback.complete(prompt, formatted=formatted, **kwargs)

    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):  # type: ignore[no-untyped-def]
        """Stream a chat from the primary (no fallback: nothing here streams synchronously)."""
        return self._primary.stream_chat(messages, **kwargs)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):  # type: ignore[no-untyped-def]
        """Stream a completion from the primary (no fallback: nothing streams synchronously)."""
        return self._primary.stream_complete(prompt, formatted=formatted, **kwargs)


def thinking_config(level: ThinkingLevel | None) -> types.GenerateContentConfig | None:
    """Return a generation config with the thinking level, or None to keep the default."""
    if level is None:
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level.upper())
    )


def warm_models(settings: Settings) -> None:
    """Build the models a question uses most, so no question waits for a client to be built.

    Each call mirrors an arguments set used on the request path (answer, summary and memory,
    rewrite and passage check, table SQL, summary answer); a test checks that those callers then
    find their model already built. Rarer stages still build theirs on first use.
    """
    small = settings.gemini_summary_model
    build_llm(settings, thinking_level=settings.answer_thinking_level)
    build_llm(settings, small)
    build_llm(settings, settings.rewrite_model or small, settings.rewrite_thinking_level)
    build_llm(settings, settings.sufficiency_model or small, settings.rewrite_thinking_level)
    build_plan_llm(
        settings, settings.table_sql_thinking_level, settings.table_sql_model,
        settings.table_sql_model_timeout_ms,
    )
    build_llm(
        settings, model=settings.summary_answer_model or settings.gemini_model,
        thinking_level=settings.summary_thinking_level,
        timeout_ms=settings.summary_answer_timeout_ms,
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
