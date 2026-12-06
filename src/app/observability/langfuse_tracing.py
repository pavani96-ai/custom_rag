"""Send question-answering traces to Langfuse when LANGFUSE_TRACING_ENABLED is true.

One trace per `/ask` request or chat turn: a root `chain` observation with the user's question
as input and the answer as output, the conversation as session, and the user as user ID. One
trace per worker indexing job, with the filename as input and the chunk count as output.
Pipeline stages (`timed_stage`) become child observations, and every LlamaIndex model,
embedding, and rerank call becomes a generation through the OpenInference instrumentor, with
model and tokens. Embedding vectors and embedded chunk text are not sent.

Langfuse adds its span processor to the app's global tracer provider (`configure_tracing` runs
first), so log lines keep their trace IDs. Its default export filter drops the HTTP span and
any other non-LLM span, and the root observation becomes the trace's app root. Off by default:
question text, retrieved passages, and table rows leave the process when it is on.
"""

import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider

from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)

ROOT_TYPE = "chain"
# Observation type per pipeline stage; stages not listed are plain spans.
STAGE_TYPES = {
    "hybrid_search": "retriever",
    "vector_search": "retriever",
    "keyword_search": "retriever",
    "table_sql_run": "tool",
    "neighbors": "retriever",
    "guard_question": "guardrail",
    "guard_answer": "guardrail",
    "scan_chunks": "guardrail",
}
LLM_METHODS = ("complete", "chat", "stream_complete", "stream_chat", "acomplete", "achat")
INSTRUMENTOR_SCOPE = "openinference"
DEFAULT_STAGE = "other"
PROMPT_TOKENS = "llm.token_count.prompt"
OUTPUT_TOKENS = "llm.token_count.completion"
TOTAL_TOKENS = "llm.token_count.total"

_client: Any = None
_environment = ""


class StageNameProcessor(SpanProcessor):
    """Names each LlamaIndex model call after the pipeline stage that made it.

    The instrumentor names generations after the client class (`GoogleGenAI.complete`); the
    stage (`table_sql`, `planner`, `answer`) says what the call did and survives model swaps.
    """

    def __init__(self, stage: Callable[[], str]) -> None:
        """Keep the function that returns the current `llm_stage` label."""
        self._stage = stage

    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        """Rename an instrumentor model-call span when a stage label is set."""
        scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
        method = span.name.rsplit(".", 1)[-1]
        stage = self._stage()
        model_call = scope.startswith(INSTRUMENTOR_SCOPE) and method in LLM_METHODS
        if model_call and stage != DEFAULT_STAGE:
            span.update_name(stage)

    def on_end(self, span: ReadableSpan) -> None:
        """Nothing to do when a span ends."""


class ThinkingTokenProcessor(SpanProcessor):
    """Counts Gemini thinking tokens as output tokens on instrumentor model calls.

    The instrumentor reads only `candidates_token_count`, so thinking tokens appear in the total
    but not in the output, and Langfuse undercounts the cost. Gemini bills them as output, as
    `token_usage` (`rag/providers/llm.py`) already counts them for the `llm_usage` log.
    `_on_ending` runs while the span can still change, before any exporter sees it.
    """

    def _on_ending(self, span: Span) -> None:
        """Add the tokens missing from prompt plus output to the output count."""
        scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
        if not scope.startswith(INSTRUMENTOR_SCOPE):
            return
        hidden = hidden_output_tokens(span.attributes or {})
        if hidden:
            span.set_attribute(OUTPUT_TOKENS, int(span.attributes[OUTPUT_TOKENS]) + hidden)

    def on_end(self, span: ReadableSpan) -> None:
        """Nothing to do when a span ends."""


def hidden_output_tokens(attributes: Any) -> int:
    """Return total minus prompt minus output tokens (Gemini thinking), or 0 when unknown."""
    counts = [attributes.get(key) for key in (PROMPT_TOKENS, OUTPUT_TOKENS, TOTAL_TOKENS)]
    if not all(isinstance(count, int) for count in counts):
        return 0
    prompt, output, total = counts
    return max(total - prompt - output, 0)


def configure_langfuse(settings: Settings) -> bool:
    """Start the Langfuse client and the LlamaIndex instrumentor once. False when tracing is off."""
    global _client, _environment
    if _client is not None:
        return True
    if not (settings.langfuse_tracing_enabled and settings.langfuse_public_key):
        return False
    from langfuse import Langfuse
    from openinference.instrumentation import TraceConfig
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

    from app.observability.llm_usage import current_stage

    _add_processor(StageNameProcessor(current_stage))
    _add_processor(ThinkingTokenProcessor())
    _environment = settings.langfuse_environment
    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.langfuse_environment,
    )
    # Vectors are noise in a trace; chunk text would copy every indexed document to Langfuse.
    config = TraceConfig(hide_embedding_vectors=True, hide_embeddings_text=True)
    LlamaIndexInstrumentor().instrument(config=config)
    logger.info("langfuse_tracing_on", environment=settings.langfuse_environment)
    return True


def _add_processor(processor: SpanProcessor) -> None:
    """Add a span processor to the app's tracer provider (set by configure_tracing)."""
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.add_span_processor(processor)


def tracing_on() -> bool:
    """True when traces are sent to Langfuse."""
    return _client is not None


def shutdown_langfuse() -> None:
    """Send the traces still queued. Called when the API stops."""
    if _client is not None:
        _client.shutdown()


def stage_observation(stage: str) -> AbstractContextManager[Any]:
    """Return a context manager that runs one pipeline stage as a typed child observation."""
    if _client is None:
        return nullcontext()
    return _client.start_as_current_observation(
        name=stage, as_type=STAGE_TYPES.get(stage, "span")
    )


def record_step(
    *, input: Any = None, output: Any = None, metadata: dict[str, Any] | None = None
) -> None:
    """Set the input, output, or metadata of the stage running now. Does nothing when off."""
    if _client is None:
        return
    _client.update_current_span(input=input, output=output, metadata=metadata)


@contextmanager
def generation(name: str, model: str, input: Any) -> Iterator["GenerationHandle"]:
    """Run a model call that LlamaIndex does not see (the router) as a generation."""
    if _client is None:
        yield GenerationHandle(None)
        return
    with _client.start_as_current_observation(
        name=name, as_type="generation", model=model, input=input
    ) as observation:
        yield GenerationHandle(observation)


class GenerationHandle:
    """Records a generation's output and token usage; does nothing when tracing is off."""

    def __init__(self, observation: Any) -> None:
        """Wrap a Langfuse generation, or None."""
        self._observation = observation

    def finish(
        self,
        output: Any,
        input_tokens: int | None,
        output_tokens: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Set the output, metadata, and, when the provider reported them, the token counts."""
        if self._observation is None:
            return
        usage = {"input": input_tokens, "output": output_tokens}
        known = {key: value for key, value in usage.items() if value is not None}
        self._observation.update(output=output, usage_details=known or None, metadata=metadata)

    def fail(self, message: str) -> None:
        """Mark the call failed with a short reason."""
        if self._observation is not None:
            self._observation.update(level="ERROR", status_message=message)


class RequestTrace:
    """One request's root observation, kept open across a streamed response."""

    def __init__(self, observation: Any, context: otel_context.Context) -> None:
        """Hold the root observation (None when off) and the context its children run in."""
        self._observation = observation
        self._context = context
        self._ended = False

    @contextmanager
    def active(self) -> Iterator[None]:
        """Run the block inside this trace, so stages and model calls nest under the root."""
        token = otel_context.attach(self._context)
        try:
            yield
        finally:
            otel_context.detach(token)

    def set_session(self, session_id: str) -> None:
        """Group this trace and the observations started after now under a conversation."""
        if self._observation is None:
            return
        from langfuse import propagate_attributes

        with self.active(), propagate_attributes(session_id=session_id):
            self._context = otel_context.get_current()

    def annotate(self, metadata: dict[str, Any]) -> None:
        """Add metadata to the root, such as the route that answered."""
        if self._observation is not None and not self._ended:
            self._observation.update(metadata=metadata)

    def end(
        self, output: Any = None, *, metadata: dict[str, Any] | None = None, error: str = ""
    ) -> None:
        """Set the answer (or the error) on the root and close it. Later calls do nothing."""
        if self._observation is None or self._ended:
            return
        self._ended = True
        if error:
            self._observation.update(level="ERROR", status_message=error, metadata=metadata)
        else:
            self._observation.update(output=output, metadata=metadata)
        self._observation.end()

    def stream(self, frames: Iterator[str]) -> Iterator[str]:
        """Yield SSE frames, producing each inside the trace; end it with the final frame."""
        try:
            while True:
                with self.active():
                    frame = next(frames, None)
                if frame is None:
                    break
                self._note_final(frame)
                yield frame
        finally:
            self.end(error="stream closed before the answer was sent")

    def _note_final(self, frame: str) -> None:
        """End the trace with the answer of a done frame or the detail of an error frame."""
        event, data = parse_frame(frame)
        if event == "done":
            self.end(data.get("answer"))
        elif event == "error":
            self.end(error=str(data.get("detail", "error")))


def start_request_trace(
    name: str,
    question: str,
    *,
    user_id: str,
    session_id: str | None,
    metadata: dict[str, str],
) -> RequestTrace:
    """Open a request's root observation with the user's question and trace attributes."""
    if _client is None:
        return RequestTrace(None, otel_context.get_current())
    from langfuse import propagate_attributes

    with _client.start_as_current_observation(
        name=name, as_type=ROOT_TYPE, input=question, end_on_exit=False
    ) as observation:
        with propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            metadata=metadata,
            trace_name=name,
            environment=_environment,
        ):
            context = otel_context.get_current()
    return RequestTrace(observation, context)


@contextmanager
def job_trace(name: str, input: Any, *, metadata: dict[str, str]) -> Iterator["StepHandle"]:
    """Run a background job (a worker task) as its own trace; a raised error marks it ERROR."""
    if _client is None:
        yield StepHandle(None)
        return
    from langfuse import propagate_attributes

    with (
        _client.start_as_current_observation(name=name, as_type=ROOT_TYPE, input=input) as root,
        propagate_attributes(metadata=metadata, trace_name=name, environment=_environment),
    ):
        try:
            yield StepHandle(root)
        except Exception as error:
            root.update(level="ERROR", status_message=type(error).__name__)
            raise


class StepHandle:
    """Sets a job trace's output; does nothing when tracing is off."""

    def __init__(self, observation: Any) -> None:
        """Wrap a Langfuse observation, or None."""
        self._observation = observation

    def finish(self, output: Any) -> None:
        """Set the job's result."""
        if self._observation is not None:
            self._observation.update(output=output)


def flush_langfuse() -> None:
    """Send queued traces now. A worker child calls this after each task."""
    if _client is not None:
        _client.flush()


def parse_frame(frame: str) -> tuple[str, dict[str, Any]]:
    """Return an SSE frame's event name and JSON data; data is empty when it is not JSON."""
    event, data = "", ""
    for line in frame.splitlines():
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = line.removeprefix("data: ")
    try:
        parsed = json.loads(data) if data else {}
    except json.JSONDecodeError:
        parsed = {}
    return event, parsed if isinstance(parsed, dict) else {}
