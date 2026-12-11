"""Langfuse tracing: off by default, one root per request, stages nested, stream answers kept.

Spans go to an in-memory exporter on an isolated tracer provider; nothing leaves the process.
"""

import json
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from async_fakes import collect
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability import tracing
from app.observability.tracing import (
    record_step,
    start_request_trace,
    timed_stage,
)
from app.utils.chat_stream import sse_frame, text_stream

pytestmark = pytest.mark.anyio

OUTPUT = "langfuse.observation.output"

LEVEL = "langfuse.observation.level"

TYPE = "langfuse.observation.type"
INPUT = "langfuse.observation.input"


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """Point the module at a Langfuse client that exports to memory only.

    Clients are singletons per public key, so each test uses its own key.
    """
    spans = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-{uuid4().hex}", secret_key="sk-lf-test",
        base_url="http://langfuse.invalid", tracer_provider=TracerProvider(), span_exporter=spans,
    )
    monkeypatch.setattr(tracing, "_client", client)
    yield spans


def _spans(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    """Flush the client and return the exported spans by name."""
    tracing._client.flush()
    return {span.name: span for span in exporter.get_finished_spans()}


def _json(span: ReadableSpan, key: str) -> Any:
    """Read one attribute of a span: JSON values decoded, plain strings as they are."""
    raw = str(span.attributes[key])
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


async def test_a_job_trace_takes_the_user_once_known_and_nests_earlier_steps(
    exporter: InMemorySpanExporter,
) -> None:
    """A step run before the user is known is a child of the job's trace, not a trace of its
    own; the root and the later steps carry the user."""
    with tracing.job_trace("research", {"question": "q"}, metadata={"collection_id": "c"}):
        with tracing._client.start_as_current_observation(name="who_am_i"):
            pass
        with tracing.trace_details({"conversation_id": "k"}, user_id="user-1"):
            with tracing._client.start_as_current_observation(name="classify"):
                pass
    spans = _spans(exporter)
    root = spans["research"]
    assert {spans["who_am_i"].context.trace_id, spans["classify"].context.trace_id} == {
        root.context.trace_id
    }
    assert spans["who_am_i"].parent.span_id == root.context.span_id
    assert spans["classify"].attributes["user.id"] == "user-1"
    assert "user.id" not in spans["who_am_i"].attributes


async def test_one_root_per_request_with_nested_stages(exporter: InMemorySpanExporter) -> None:
    """The root holds the question, answer, user, and session; stages nest under it, typed."""
    trace = start_request_trace(
        "chat-turn", "Top product?", user_id="u1", session_id="c1",
        metadata={"collection_id": "k1"},
    )
    with trace.active(), timed_stage("table_sql_run"):
        record_step(input="SELECT product FROM t", output={"rows": [["Keyboard"]]})
    frames = [sse_frame("delta", {"text": "Key"}), sse_frame("done", {"answer": "Keyboard"})]
    assert await collect(trace.stream(text_stream(*frames))) == frames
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
async def test_a_failed_or_cut_stream_ends_the_trace_as_an_error(
    exporter: InMemorySpanExporter, frames: list[str], message: str
) -> None:
    """An error frame, or a stream that stops before done, marks the root ERROR."""
    trace = start_request_trace("chat-turn", "q", user_id="u", session_id=None, metadata={})
    await collect(trace.stream(text_stream(*frames)))
    root = _spans(exporter)["chat-turn"]
    assert root.attributes[LEVEL] == "ERROR"
    assert root.attributes["langfuse.observation.status_message"] == message


class FakeSpan:
    """A span with a scope name, a span name, and the attributes set on it."""

    def __init__(self, scope: str, name: str) -> None:
        """Keep the scope and name."""
        self.instrumentation_scope = type("Scope", (), {"name": scope})()
        self.name = name
        self.attributes: dict[str, str] = {}

    def set_attribute(self, key: str, value: str) -> None:
        """Record one attribute."""
        self.attributes[key] = value


def test_agent_spans_are_exported_and_typed() -> None:
    """Spans of tracers named `agents.*` pass the export filter and get an observation type."""
    worker = FakeSpan("agents.workers.runtime.execution", "worker.grader.grade")
    node = FakeSpan("agents.middleware.node", "node.retrieve")
    other = FakeSpan("agents.cache.answer_cache", "agent.cache")
    processor = tracing.AgentObservationProcessor()

    for span in (worker, node, other):
        processor.on_start(span)  # type: ignore[arg-type]

    assert tracing.export_span(worker)  # type: ignore[arg-type]
    assert worker.attributes[tracing.OBSERVATION_TYPE] == "agent"
    assert node.attributes[tracing.OBSERVATION_TYPE] == "chain"
    assert other.attributes == {}
