"""Tracing: OpenTelemetry spans, Langfuse traces, stage timing, and captured table queries.

Spans are created in-process so log lines carry trace IDs; no exporter is attached here. When
LANGFUSE_TRACING_ENABLED is true, Langfuse gets one trace per `/ask` request or chat turn (a
root `chain` observation with the question as input and the answer as output, the conversation
as session, the user as user ID) and one per worker indexing job. Pipeline stages
(`timed_stage`, including embedding and rerank) become child observations, and every LlamaIndex
model call becomes a generation through the OpenInference instrumentor, with model and tokens.
Embedding vectors and embedded chunk text are not sent. Langfuse adds its span processor to the
app's global tracer provider (`configure_tracing` runs first), so log lines keep their trace
IDs. Off by default: question text, retrieved passages, and table rows leave the process when
it is on.

`StageClock` records elapsed-time marks for one request (retrieval done, first token).
`capture_sql()` collects the table queries a request ran, for callers that ask to see them
(evals); the multistep executor runs steps in copies of the caller's context, so every step
appends to the same list.
"""

import datetime
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from decimal import Decimal
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.trace import Tracer

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import record_stage
from app.schema.models import ExecutedQuery

# OpenTelemetry tracer and stage spans.

logger = get_logger(__name__)


def configure_tracing(service_name: str) -> None:
    """Install a global tracer provider tagged with the service name. Safe to call twice."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    trace.set_tracer_provider(provider)


def current_trace_id() -> str | None:
    """Return the active span's trace ID as 32 hex characters, or None outside a span."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def get_tracer(name: str) -> Tracer:
    """Return a tracer for the named component."""
    return trace.get_tracer(name)


@contextmanager
def timed_stage(stage: str) -> Iterator[None]:
    """Run one pipeline stage inside a span and log its duration, even when it fails.

    Logs carry the stage name and milliseconds only, never question or document text.
    """
    started = time.perf_counter()
    with _stage_span(stage):
        try:
            yield
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info("stage_timing", stage=stage, duration_ms=duration_ms)
            record_stage(stage, duration_ms)


def _stage_span(stage: str) -> AbstractContextManager[Any]:
    """A Langfuse observation for the stage when tracing is on, else a plain span."""
    if tracing_on():
        return stage_observation(stage)
    return get_tracer(__name__).start_as_current_span(stage)


# Langfuse traces for requests and worker jobs.


ROOT_TYPE = "chain"
# Observation type per pipeline stage; stages not listed are plain spans.
STAGE_TYPES = {
    "hybrid_search": "retriever", "vector_search": "retriever", "keyword_search": "retriever",
    "table_sql_run": "tool", "neighbors": "retriever", "rerank": "retriever",
    "embed_chunks": "embedding", "guard_answer": "guardrail", "scan_chunks": "guardrail",
    "sufficiency": "evaluator",
}
LLM_METHODS = (
    "complete", "chat", "stream_complete", "stream_chat",
    "acomplete", "achat", "astream_complete", "astream_chat",
)
INSTRUMENTOR_SCOPE = "openinference"
# The agents' tracers are named after their modules (`agents.supervisor.research`). Langfuse
# exports only LLM-instrumentor spans by default, so these scopes are added.
AGENT_SCOPE = "agents."
OBSERVATION_TYPE = "langfuse.observation.type"
# Observation type by span-name prefix: a worker run is an agent, a graph node a chain, and the
# calls out to other services are tools.
AGENT_SPAN_TYPES = {
    "worker.": "agent", "node.": "chain", "question": "chain", "ingest": "chain",
    "mesh.call.": "tool", "a2a.send.": "tool", "rag.": "tool", "arxiv.": "tool",
}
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


def is_agent_span(span: ReadableSpan) -> bool:
    """True for a span made by a tracer in the `agents` package."""
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    return scope.startswith(AGENT_SCOPE)


def export_span(span: ReadableSpan) -> bool:
    """Langfuse's default filter plus the agents' own spans."""
    from langfuse import is_default_export_span

    return is_agent_span(span) or is_default_export_span(span)


class AgentObservationProcessor(SpanProcessor):
    """Gives each agent span a Langfuse observation type from its name (see AGENT_SPAN_TYPES)."""

    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        """Set the type of an agent span; spans with an unlisted name stay plain spans."""
        if not is_agent_span(span):
            return
        for prefix, kind in AGENT_SPAN_TYPES.items():
            if span.name.startswith(prefix):
                span.set_attribute(OBSERVATION_TYPE, kind)
                return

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

    from app.observability.metrics import current_stage

    _add_processor(StageNameProcessor(current_stage))
    _add_processor(ThinkingTokenProcessor())
    _add_processor(AgentObservationProcessor())
    _environment = settings.langfuse_environment
    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url, environment=settings.langfuse_environment,
        should_export_span=export_span,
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
    return _client.start_as_current_observation(name=stage, as_type=STAGE_TYPES.get(stage, "span"))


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
        self, output: Any, input_tokens: int | None, output_tokens: int | None,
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

    def score(self, name: str, value: str) -> None:
        """Add a categorical score to the trace, such as its route or how the answer ended.

        Scores, unlike tags, can be set once the route is known; the Traces table filters on them.
        """
        if self._observation is not None:
            self._observation.score_trace(name=name, value=value, data_type="CATEGORICAL")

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

    async def stream(self, frames: AsyncIterator[str]) -> AsyncIterator[str]:
        """Yield SSE frames, producing each inside the trace; end it with the final frame."""
        try:
            while True:
                with self.active():
                    frame = await anext(frames, None)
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
    name: str, question: str, *, user_id: str, session_id: str | None, metadata: dict[str, str],
) -> RequestTrace:
    """Open a request's root observation with the user's question and trace attributes."""
    if _client is None:
        return RequestTrace(None, otel_context.get_current())
    from langfuse import propagate_attributes

    with _client.start_as_current_observation(
        name=name, as_type=ROOT_TYPE, input=question, end_on_exit=False
    ) as observation:
        with propagate_attributes(
            user_id=user_id, session_id=session_id, metadata=metadata, trace_name=name,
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


@contextmanager
def trace_details(metadata: dict[str, str], user_id: str | None = None) -> Iterator[None]:
    """Add the user and metadata to the open trace from here on; does nothing when tracing is off.

    For a job whose user is known only after it started (the research run asks the RAG first, as
    a step of its own trace). Spans opened before this point do not get them.
    """
    if _client is None:
        yield
        return
    from langfuse import propagate_attributes

    with propagate_attributes(user_id=user_id, metadata=metadata):
        yield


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


# Elapsed-time marks for one request.

class StageClock:
    """Record how many milliseconds after the clock started each named stage was reached."""

    def __init__(self) -> None:
        """Start the clock now."""
        self._started = time.perf_counter()
        self._marks: dict[str, float] = {}

    def mark(self, stage: str) -> None:
        """Record the elapsed time for a stage. Only the first mark for a stage is kept."""
        if stage not in self._marks:
            self._marks[stage] = round((time.perf_counter() - self._started) * 1000, 2)

    def elapsed_ms(self, stage: str) -> float | None:
        """Return the milliseconds recorded for a stage, or None if it was never reached."""
        return self._marks.get(stage)


# Table queries a request ran (evals).

_queries: ContextVar[list[ExecutedQuery] | None] = ContextVar("sql_capture", default=None)


@contextmanager
def capture_sql() -> Iterator[list[ExecutedQuery]]:
    """Keep the queries run inside this block in the yielded list."""
    queries: list[ExecutedQuery] = []
    token = _queries.set(queries)
    try:
        yield queries
    finally:
        _queries.reset(token)


def record_query(sql: str, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
    """Keep one query that ran and its result rows, when capture is on."""
    queries = _queries.get()
    if queries is None:
        return
    plain_rows = [[json_value(cell) for cell in row] for row in rows]
    queries.append(ExecutedQuery(sql=sql, columns=columns, rows=plain_rows))


def json_value(value: Any) -> Any:
    """Return a cell as a JSON-safe value: numbers as floats, dates as ISO text."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return str(value)
