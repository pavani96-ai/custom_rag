"""The model NeMo Guardrails calls: our LlamaIndex Gemini model, so guard calls are logged.

NeMo 0.25 takes any class with `generate_async` registered by name. This one builds the model
with `build_llm` and runs its blocking `chat` in a worker thread, because the Gemini async
client is tied to one event loop and each guard check runs in its own loop. The caller names
the stage with `llm_stage`; the thread inherits it, so each call is logged as `llm_usage`.
"""

import asyncio
from typing import Any

from llama_index.core.llms import ChatMessage, MessageRole
from nemoguardrails.llm.providers import register_provider
from nemoguardrails.types import LLMResponse

from app.config.settings import Settings, get_settings
from app.rag.providers.llm import build_llm

PROVIDER_NAME = "llamaindex"
GUARD_THINKING_LEVEL = "low"


def guard_model(settings: Settings) -> str:
    """Return the model that runs the guard rails: GUARDRAILS_MODEL, else the summary model."""
    return settings.guardrails_model or settings.gemini_summary_model


class GuardModel:
    """A NeMo model backed by `build_llm`; it answers the rail prompts."""

    def __init__(self, model: str = "guard", **_: Any) -> None:
        """Keep the model label NeMo gave; the real model comes from the settings."""
        self._model = model

    async def generate_async(
        self, prompt: str | list[Any], *, stop: list[str] | None = None, **_: Any
    ) -> LLMResponse:
        """Answer one rail prompt with the guard model."""
        settings = get_settings()
        llm = build_llm(settings, guard_model(settings), GUARD_THINKING_LEVEL)
        reply = await asyncio.to_thread(llm.chat, _messages(prompt))
        return LLMResponse(content=str(reply.message.content or ""))

    async def stream_async(self, prompt: str | list[Any], **_: Any) -> Any:
        """Streaming is not used by the self-check rails."""
        raise NotImplementedError("Guard rails do not stream.")
        yield  # pragma: no cover  (makes this an async generator, as NeMo expects)

    @property
    def model_name(self) -> str:
        """The model label from the rails config."""
        return self._model

    @property
    def provider_name(self) -> str:
        """The provider name this class is registered under."""
        return PROVIDER_NAME

    @property
    def provider_url(self) -> None:
        """No URL: calls go through the Gemini client."""
        return None


def _messages(prompt: str | list[Any]) -> list[ChatMessage]:
    """Turn NeMo's prompt (text or chat messages) into LlamaIndex messages."""
    if isinstance(prompt, str):
        return [ChatMessage(role=MessageRole.USER, content=prompt)]
    return [
        ChatMessage(role=MessageRole.USER, content=_text(message.content)) for message in prompt
    ]


def _text(content: Any) -> str:
    """Return a message's text; content may be a list of parts."""
    if isinstance(content, str):
        return content
    return " ".join(str(part.get("text", "")) for part in content or [] if isinstance(part, dict))


def register_guard_provider() -> None:
    """Register the guard model with NeMo under its provider name."""
    register_provider(PROVIDER_NAME, GuardModel)
