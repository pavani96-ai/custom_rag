"""Langfuse tracing: off by default, one root per request, stages nested, stream answers kept.

Spans go to an in-memory exporter on an isolated tracer provider; nothing leaves the process.
"""

import contextvars
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config.settings import Settings
from app.observability import langfuse_tracing
from app.observability.langfuse_tracing import (
    OUTPUT_TOKENS,
    PROMPT_TOKENS,
    TOTAL_TOKENS,
    StageNameProcessor,
    ThinkingTokenProcessor,
    generation,
    parse_frame,
    record_step,
    start_request_trace,
)
from app.observability.tracing import timed_stage
from app.rag.routing import summary
from app.utils.chat import sse_frame
from app.workers import tasks

TYPE = "langfuse.observation.type"
INPUT = "langfuse.observation.input"
OUTPUT = "langfuse.observation.output"
LEVEL = "langfuse.observation.level"


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """Point the module at a Langfuse client that exports to memory only.

    Clients are singletons per public key, so each test uses its own key.
    """
    spans = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-{uuid4().hex}",
        secret_key="sk-lf-test",
        base_url="http://langfuse.invalid",
        tracer_provider=TracerProvider(),
        span_exporter=spans,
    )
    monkeypatch.setattr(langfuse_tracing, "_client", client)
    yield spans


def _spans(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    """Flush the client and return the exported spans by name."""
    langfuse_tracing._client.flush()
    return {span.name: span for span in exporter.get_finished_spans()}


def _json(span: ReadableSpan, key: str) -> Any:
    """Read one attribute of a span: JSON values decoded, plain strings as they are."""
    raw = str(span.attributes[key])
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def test_tracing_is_off_unless_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys alone do not send traces; with tracing off every helper is a no-op."""
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    settings = Settings(langfuse_public_key="pk-lf-x", langfuse_tracing_enabled=False)
    assert not langfuse_tracing.configure_langfuse(settings)
    trace = start_request_trace("chat-turn", "q", user_id="u", session_id=None, metadata={})
    with trace.active(), timed_stage("rerank"):
        record_step(input="q", output=[])
    assert list(trace.stream(iter([sse_frame("done", {"answer": "a"})]))) != []
    trace.end("a")


def test_one_root_per_request_with_nested_stages(exporter: InMemorySpanExporter) -> None:
    """The root holds the question, answer, user, and session; stages nest under it, typed."""
    trace = start_request_trace(
        "chat-turn", "Top product?", user_id="u1", session_id="c1",
        metadata={"collection_id": "k1"},
    )
    with trace.active(), timed_stage("table_sql_run"):
        record_step(input="SELECT product FROM t", output={"rows": [["Keyboard"]]})
    frames = [sse_frame("delta", {"text": "Key"}), sse_frame("done", {"answer": "Keyboard"})]
    assert list(trace.stream(iter(frames))) == frames
    spans = _spans(exporter)
    root, step = spans["chat-turn"], spans["table_sql_run"]
    assert (root.attributes[TYPE], _json(root, INPUT), _json(root, OUTPUT)) == (
        "chain", "Top product?", "Keyboard",
    )
    assert (root.attributes["user.id"], root.attributes["session.id"]) == ("u1", "c1")
    assert step.parent is not None and step.parent.span_id == root.context.span_id
    assert (step.attributes[TYPE], _json(step, INPUT)) == ("tool", "SELECT product FROM t")
    assert step.attributes["session.id"] == "c1"


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        ([sse_frame("error", {"detail": "No answer"})], "No answer"),
        ([sse_frame("delta", {"text": "x"})], "stream closed before the answer was sent"),
    ],
)
def test_a_failed_or_cut_stream_ends_the_trace_as_an_error(
    exporter: InMemorySpanExporter, frames: list[str], message: str
) -> None:
    """An error frame, or a stream that stops before done, marks the root ERROR."""
    trace = start_request_trace("chat-turn", "q", user_id="u", session_id=None, metadata={})
    list(trace.stream(iter(frames)))
    root = _spans(exporter)["chat-turn"]
    assert root.attributes[LEVEL] == "ERROR"
    assert root.attributes["langfuse.observation.status_message"] == message


def test_router_call_is_a_generation_with_tokens(exporter: InMemorySpanExporter) -> None:
    """A model call outside LlamaIndex records its model, output, and token usage."""
    with generation("route-question", "jev-latest", "Top product?") as call:
        call.finish({"route": "sql"}, 120, 8)
    span = _spans(exporter)["route-question"]
    assert span.attributes[TYPE] == "generation"
    assert span.attributes["langfuse.observation.model.name"] == "jev-latest"
    assert _json(span, "langfuse.observation.usage_details") == {"input": 120, "output": 8}


def test_parse_frame_reads_event_and_json() -> None:
    """Frames that are not JSON give empty data instead of failing the stream."""
    assert parse_frame(sse_frame("done", {"answer": "a"})) == ("done", {"answer": "a"})
    assert parse_frame("event: delta\ndata: not json\n\n") == ("delta", {})


def test_summary_map_calls_run_in_the_callers_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Map calls on worker threads see the caller's context, so their spans nest in the trace."""
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="lost")
    monkeypatch.setattr(summary, "build_llm", lambda *args, **kwargs: None)
    monkeypatch.setattr(summary, "_extract_batch", lambda llm, batch: marker.get())
    marker.set("kept")
    settings = Settings(summary_map_batch=1, summary_map_workers=2)
    assert summary.extract_notes(settings, ["a", "b", "c"]) == ["kept", "kept", "kept"]


def test_model_calls_are_named_after_their_stage() -> None:
    """Instrumentor model calls take the llm_stage name; other spans keep theirs."""
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(StageNameProcessor(lambda: "table_sql"))
    provider.add_span_processor(SimpleSpanProcessor(spans))
    tracer = provider.get_tracer("openinference.instrumentation.llama_index")
    for name in ("GoogleGenAI.complete", "JinaEmbedding.get_query_embedding"):
        tracer.start_span(name).end()
    provider.get_tracer("app").start_span("GoogleGenAI.chat").end()
    assert [span.name for span in spans.get_finished_spans()] == [
        "table_sql", "JinaEmbedding.get_query_embedding", "GoogleGenAI.chat",
    ]


def test_session_set_after_start_reaches_root_and_later_stages(
    exporter: InMemorySpanExporter,
) -> None:
    """A chat's conversation is known only after the turn opens; it still groups the trace."""
    trace = start_request_trace("chat-turn", "q", user_id="u", session_id=None, metadata={})
    trace.set_session("c9")
    with trace.active(), timed_stage("rewrite_question"):
        pass
    trace.end("a")
    spans = _spans(exporter)
    assert spans["chat-turn"].attributes["session.id"] == "c9"
    assert spans["rewrite_question"].attributes["session.id"] == "c9"


def test_thinking_tokens_count_as_output_on_model_calls() -> None:
    """Gemini thinking tokens (in the total, not the output) are billed as output."""
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ThinkingTokenProcessor())
    provider.add_span_processor(SimpleSpanProcessor(spans))
    usage = {PROMPT_TOKENS: 694, OUTPUT_TOKENS: 54, TOTAL_TOKENS: 830}
    provider.get_tracer("openinference.instrumentation.llama_index").start_span(
        "table_sql", attributes=usage
    ).end()
    provider.get_tracer("app").start_span("other", attributes=usage).end()
    provider.get_tracer("openinference.x").start_span("no_total", attributes={
        PROMPT_TOKENS: 10, OUTPUT_TOKENS: 5,
    }).end()
    outputs = [span.attributes[OUTPUT_TOKENS] for span in spans.get_finished_spans()]
    assert outputs == [136, 54, 5]


def _fake_worker(monkeypatch: pytest.MonkeyPatch, index: Any) -> list[str]:
    """Stub the task's clients and storage; record job outcomes."""
    outcomes: list[str] = []

    @contextmanager
    def clients(settings: Settings) -> Iterator[tuple[Mock, Mock]]:
        """Yield placeholder database and search clients."""
        yield Mock(), Mock()

    monkeypatch.setattr(tasks, "_task_clients", clients)
    monkeypatch.setattr(tasks, "_lock_document", lambda conn, document_id: None)
    monkeypatch.setattr(tasks, "build_storage", lambda settings: Mock())
    monkeypatch.setattr(tasks, "JinaEmbedder", lambda settings, task: Mock())
    monkeypatch.setattr(tasks, "record_job_outcome", lambda name, outcome: outcomes.append(outcome))
    monkeypatch.setattr(tasks, "index_document", index)
    return outcomes


def _run_index_task() -> int:
    """Run the indexing task in-process for one document."""
    return tasks.index_document_task("j1", "d1", "c1", "w1", "notes.pdf", "k/notes.pdf")


def test_worker_job_is_one_trace_with_its_stages(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An indexing job is a root with the filename in and the chunk count out; stages nest."""

    def index(**kwargs: Any) -> int:
        """Run one parse stage and report three chunks."""
        with timed_stage("parse_document"):
            record_step(output={"pages": 2, "chunks": 3})
        return 3

    outcomes = _fake_worker(monkeypatch, index)
    assert _run_index_task() == 3
    spans = _spans(exporter)
    root, parse = spans["index-document"], spans["parse_document"]
    assert (_json(root, INPUT), _json(root, OUTPUT)) == ({"filename": "notes.pdf"}, {"chunks": 3})
    assert _json(root, "langfuse.trace.metadata.document_id") == "d1"
    assert parse.parent is not None and parse.parent.span_id == root.context.span_id
    assert outcomes == ["completed"]


def test_a_failed_worker_job_marks_the_trace_error(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task still raises, and the trace says which error ended it."""

    def index(**kwargs: Any) -> int:
        """Fail like a broken parser."""
        raise ValueError("bad file")

    outcomes = _fake_worker(monkeypatch, index)
    with pytest.raises(ValueError, match="bad file"):
        _run_index_task()
    root = _spans(exporter)["index-document"]
    assert root.attributes[LEVEL] == "ERROR"
    assert root.attributes["langfuse.observation.status_message"] == "ValueError"
    assert outcomes == ["raised"]
