"""Log the tokens and cost of every model call, labeled with the pipeline stage that made it.

Gemini calls go through LlamaIndex, which emits a start and an end event for every chat and
completion call (streams end when the last chunk is read). One handler on the root dispatcher
pairs them by span, reads the token counts from the response, and writes one `llm_usage` log
line per call. Calls that do not go through LlamaIndex (the TypeSafe router) call
`record_call` directly. Call sites name their stage with `llm_stage`.
"""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events import BaseEvent
from llama_index.core.instrumentation.events.llm import (
    LLMChatEndEvent,
    LLMChatStartEvent,
    LLMCompletionEndEvent,
    LLMCompletionStartEvent,
)
from llama_index.core.llms import LLM

from app.config.settings import Settings, get_settings
from app.observability import get_logger
from app.observability.metrics import llm_cost_usd, record_llm_usage
from app.rag.providers.llm import cached_input_tokens, token_usage

logger = get_logger(__name__)

DEFAULT_STAGE = "other"
MODEL_PREFIX = "models/"
_stage: ContextVar[str] = ContextVar("llm_stage", default=DEFAULT_STAGE)
_installed = False
_install_lock = threading.Lock()


@contextmanager
def llm_stage(name: str) -> Iterator[None]:
    """Label the model calls made inside this block with a stage name."""
    token = _stage.set(name)
    try:
        yield
    finally:
        _stage.reset(token)


def stream_text(llm: LLM, prompt: str, stage: str) -> Iterator[str]:
    """Start one streamed completion under a stage label and return its text pieces.

    The stage is set only while the stream is created: a generator resumed across yields can
    run in another context, where resetting the context variable raises ValueError.
    """
    with llm_stage(stage):
        stream = llm.stream_complete(prompt)
    return (response.delta for response in stream if response.delta)


def current_stage() -> str:
    """Return the stage label of the model calls made now."""
    return _stage.get()


def model_prices(settings: Settings, model: str) -> tuple[float, float]:
    """Return (input, output) USD per million tokens for a model; 0, 0 when none is set.

    LLM_PRICES_PER_MTOK holds prices per model. The GEMINI_*_PRICE_PER_MTOK pair is the
    fallback for GEMINI_MODEL, as before.
    """
    name = model.removeprefix(MODEL_PREFIX)
    prices = settings.llm_prices_per_mtok.get(name)
    if prices is not None:
        return prices[0], prices[1]
    if name == settings.gemini_model:
        return settings.gemini_input_price_per_mtok, settings.gemini_output_price_per_mtok
    return 0.0, 0.0


def record_call(
    stage: str, model: str, input_tokens: int | None, output_tokens: int | None,
    duration_ms: float | None = None, cached_tokens: int = 0,
) -> None:
    """Log one model call's tokens and cost, and add them to the metrics when known.

    cached_tokens are input tokens served from Gemini's prompt cache; they are billed at
    GEMINI_CACHED_INPUT_PRICE_FACTOR of the input price.
    """
    cost = None
    if input_tokens is not None and output_tokens is not None:
        settings = get_settings()
        saved = cached_tokens * (1 - settings.gemini_cached_input_price_factor)
        billed_input = max(0.0, input_tokens - saved)
        cost = llm_cost_usd(billed_input, output_tokens, *model_prices(settings, model))
        record_llm_usage(model, stage, input_tokens, output_tokens, cost)
    logger.info(
        "llm_usage", stage=stage, model=model.removeprefix(MODEL_PREFIX), input_tokens=input_tokens,
        cached_input_tokens=cached_tokens, output_tokens=output_tokens,
        cost_usd=None if cost is None else round(cost, 8),
        duration_ms=None if duration_ms is None else round(duration_ms, 2),
    )


class UsageEventHandler(BaseEventHandler):
    """Pairs LlamaIndex LLM start and end events and records each finished call."""

    @classmethod
    def class_name(cls) -> str:
        """Name of this handler for LlamaIndex."""
        return "UsageEventHandler"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        """Remember a call's model and start time, then record it when it ends."""
        if isinstance(event, (LLMChatStartEvent, LLMCompletionStartEvent)):
            _remember_start(event)
        elif isinstance(event, (LLMChatEndEvent, LLMCompletionEndEvent)):
            _record_end(event)


_started: dict[str, tuple[str, str, float]] = {}
_started_lock = threading.Lock()


def _remember_start(event: LLMChatStartEvent | LLMCompletionStartEvent) -> None:
    """Keep the model, stage, and start time of a call under its span."""
    model = str((event.model_dict or {}).get("model", "")) or "unknown"
    with _started_lock:
        _started[str(event.span_id)] = (model, current_stage(), time.perf_counter())


def _record_end(event: LLMChatEndEvent | LLMCompletionEndEvent) -> None:
    """Record a finished call with the model and stage from its start event."""
    with _started_lock:
        model, stage, started = _started.pop(
            str(event.span_id), ("unknown", current_stage(), time.perf_counter())
        )
    usage = token_usage(getattr(event.response, "raw", None))
    input_tokens, output_tokens = usage if usage is not None else (None, None)
    duration_ms = (time.perf_counter() - started) * 1000
    cached = cached_input_tokens(getattr(event.response, "raw", None))
    record_call(stage, model, input_tokens, output_tokens, duration_ms, cached)


def install_usage_logging() -> None:
    """Add the usage handler to the root LlamaIndex dispatcher once per process."""
    global _installed
    with _install_lock:
        if _installed:
            return
        get_dispatcher().add_event_handler(UsageEventHandler())
        _installed = True
