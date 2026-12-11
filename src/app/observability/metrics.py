"""Metrics: OpenTelemetry instruments, scrape-time gauges, and model-call token usage.

OpenTelemetry metrics go to Prometheus when APP_MODE is local, Cloud Monitoring otherwise.
Instruments are module-level. Labels are route templates, stage names, status classes, and task
outcomes only. Document, user, and conversation IDs never become labels, so the number of series
stays bounded.

Gauges (queue depth, documents by status, freshness) are read when Prometheus scrapes, because
that state lives in Redis or PostgreSQL. A read that fails produces no sample for that scrape,
so the dashboards show a gap rather than a made-up zero.

Model calls: LlamaIndex emits a start and an end event for every chat and completion call
(streams end when the last chunk is read). One handler on the root dispatcher pairs them by
span, reads the token counts, and writes one `llm_usage` log line and metric per call. Calls
that do not go through LlamaIndex (the TypeSafe router) call `record_call` directly. Call sites
name their stage with `llm_stage`.
"""

import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import aiohttp
import httpx
import psycopg
import redis
from google.api_core import exceptions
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
from opentelemetry import metrics as otel_metrics
from opentelemetry.metrics import CallbackOptions, Counter, Histogram, Meter, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource

from app.config.settings import Settings, get_settings
from app.db.database import connect_db
from app.observability.logs import get_logger

# OpenTelemetry instruments and recorders.

METER_NAME = "rag"
CLOUD_EXPORT_INTERVAL_MS = 60_000
MS_PER_SECOND = 1000
# HTTP statuses that mean the provider's deadline passed (Vertex answers 504 DEADLINE_EXCEEDED).
TIMEOUT_CODES = frozenset({408, 504})
TOKENS_PER_MILLION = 1_000_000

logger = get_logger(__name__)
_started = False


# Histogram buckets in seconds. The SDK defaults are sized for milliseconds, so they are set here.
REQUEST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
STAGE_BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
FIRST_TOKEN_BUCKETS = (0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 30)
STEP_BUCKETS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30)
# Duration histograms of the agents: seconds, as above (long ones like stages, short like requests).
AGENT_BUCKETS = {
    "agent_question_duration": STAGE_BUCKETS, "agent_node_duration": STAGE_BUCKETS,
    "agent_worker_duration": STAGE_BUCKETS, "agent_http_duration": REQUEST_BUCKETS,
    "agent_question_steps": STEP_BUCKETS,
}


class RagMetrics:
    """The application's instruments, all created on one meter. Durations are in seconds."""

    def __init__(self, meter: Meter) -> None:
        """Create every instrument once."""
        self.request_duration: Histogram = meter.create_histogram(
            "rag_request_duration", unit="s", description="HTTP request duration by route."
        )
        self.request_errors: Counter = meter.create_counter(
            "rag_request_errors", description="HTTP responses with a 5xx status."
        )
        self.stage_duration: Histogram = meter.create_histogram(
            "rag_stage_duration", unit="s", description="Duration of one pipeline stage."
        )
        self.first_token: Histogram = meter.create_histogram(
            "rag_chat_first_token", unit="s",
            description="Time from chat request arrival to the first visible token, by route.",
        )
        self.job_outcomes: Counter = meter.create_counter(
            "rag_job_outcomes", description="Worker task outcomes by task name."
        )
        self.sufficiency_checks: Counter = meter.create_counter(
            "rag_sufficiency_checks",
            description="Multihop passage checks by outcome: enough, retried, or failed.",
        )
        self.provider_errors: Counter = meter.create_counter(
            "rag_provider_errors", description="Failed provider calls by provider and kind."
        )
        self.provider_retries: Counter = meter.create_counter(
            "rag_provider_retries", description="Provider calls retried after a rate limit."
        )
        self.provider_rate_limited: Counter = meter.create_counter(
            "rag_provider_rate_limited", description="Provider calls rejected for rate limits."
        )
        self.query_routes: Counter = meter.create_counter(
            "rag_query_route", description="Questions by the route they took."
        )
        self.llm_tokens: Counter = meter.create_counter(
            "rag_llm_tokens", unit="{token}", description="Model tokens by model, stage, direction."
        )
        self.llm_cost: Counter = meter.create_counter(
            "rag_llm_cost", unit="USD", description="Model spend by model and stage, from prices."
        )
        self.answer_outcomes: Counter = meter.create_counter(
            "rag_answer_outcomes", description="Answers by route and how they ended."
        )
        self.ingest_paths: Counter = meter.create_counter(
            "rag_ingest_path", description="Indexed text documents by the reader that chunked them."
        )
        self.summary_cache: Counter = meter.create_counter(
            "rag_summary_cache", description="Stored generic summary lookups, hit or miss."
        )
        self.table_query_failures: Counter = meter.create_counter(
            "rag_table_query_failures", description="Failed table SQL attempts by reason."
        )
        self._create_agent_instruments(meter)

    def _create_agent_instruments(self, meter: Meter) -> None:
        """Create the QueryMesh agents' instruments (names start with `agent_`)."""
        self.agent_questions: Counter = meter.create_counter(
            "agent_questions", description="Research questions by how they ended."
        )
        self.agent_question_duration: Histogram = meter.create_histogram(
            "agent_question_duration", unit="s", description="Research question duration."
        )
        self.agent_question_steps: Histogram = meter.create_histogram(
            "agent_question_steps", description="Graph steps one research question used."
        )
        self.agent_node_duration: Histogram = meter.create_histogram(
            "agent_node_duration", unit="s", description="Duration of one graph node by outcome."
        )
        self.agent_worker_calls: Counter = meter.create_counter(
            "agent_worker_calls", description="Worker skill runs by worker, skill, and outcome."
        )
        self.agent_worker_duration: Histogram = meter.create_histogram(
            "agent_worker_duration", unit="s", description="Duration of one worker skill run."
        )
        self.agent_http_calls: Counter = meter.create_counter(
            "agent_http_calls", description="Agent calls to the RAG API and arXiv by status class."
        )
        self.agent_http_duration: Histogram = meter.create_histogram(
            "agent_http_duration", unit="s", description="Duration of one agent HTTP call."
        )
        self.agent_papers: Counter = meter.create_counter(
            "agent_papers", description="arXiv papers the agents ingested, by outcome."
        )
        self.agent_cache: Counter = meter.create_counter(
            "agent_cache", description="Agent answer cache lookups and stores by result."
        )


_instruments = RagMetrics(otel_metrics.get_meter(METER_NAME))


def setup_metrics(
    service_name: str, start_http_server: bool = True, port: int | None = None
) -> None:
    """Install the meter provider for this process. Call once per process.

    API startup calls it with the default port. Each Celery pool child calls it after the fork
    with its own port, because children do not share memory with the parent.
    """
    global _started
    if _started:
        return
    settings = get_settings()
    readers = build_readers(settings, start_http_server, port or settings.metrics_port)
    resource = Resource.create({"service.name": service_name})
    provider = MeterProvider(resource=resource, metric_readers=readers, views=bucket_views())
    otel_metrics.set_meter_provider(provider)
    _started = True


def bucket_views() -> list[View]:
    """Give each duration histogram buckets in seconds, replacing the millisecond defaults."""
    return [
        View(
            instrument_name="rag_request_duration",
            aggregation=ExplicitBucketHistogramAggregation(REQUEST_BUCKETS),
        ),
        View(
            instrument_name="rag_stage_duration",
            aggregation=ExplicitBucketHistogramAggregation(STAGE_BUCKETS),
        ),
        View(
            instrument_name="rag_chat_first_token",
            aggregation=ExplicitBucketHistogramAggregation(FIRST_TOKEN_BUCKETS),
        ),
        *[
            View(instrument_name=name, aggregation=ExplicitBucketHistogramAggregation(buckets))
            for name, buckets in AGENT_BUCKETS.items()
        ],
    ]


def build_readers(settings: Settings, start_http_server: bool, port: int) -> list[MetricReader]:
    """Choose the export path from APP_MODE: Prometheus when local, Cloud Monitoring in cloud."""
    if settings.is_cloud:
        return [_cloud_reader(settings.google_cloud_project)]
    return [_prometheus_reader(start_http_server, port)]


def _prometheus_reader(start_http_server: bool, port: int) -> MetricReader:
    """Pull reader: the Prometheus client serves the collected metrics on the given port."""
    from opentelemetry.exporter.prometheus import PrometheusMetricReader

    reader = PrometheusMetricReader()
    if start_http_server:
        _serve_prometheus(port)
    return reader


def _serve_prometheus(port: int) -> None:
    """Start the Prometheus HTTP endpoint. A port already held by another process is logged."""
    from prometheus_client import start_http_server

    try:
        start_http_server(port)
    except OSError:
        logger.warning("metrics_port_in_use", port=port)


def _cloud_reader(project_id: str) -> MetricReader:
    """Push reader: sends the collected metrics to Cloud Monitoring once a minute.

    add_unique_identifier gives each process its own time series, so pool children do not
    write into the same series.
    """
    from opentelemetry.exporter.cloud_monitoring import CloudMonitoringMetricsExporter

    exporter = CloudMonitoringMetricsExporter(
        project_id=project_id or None, add_unique_identifier=True
    )
    return PeriodicExportingMetricReader(exporter, export_interval_millis=CLOUD_EXPORT_INTERVAL_MS)


def record_request(method: str, route: str, status_code: int, duration_ms: float) -> None:
    """Record one HTTP response. The route is the template, such as /collections/{id}/ask."""
    attributes: dict[str, Any] = {
        "http.request.method": method, "http.route": route,
        "http.response.status_class": f"{status_code // 100}xx",
    }
    _instruments.request_duration.record(_seconds(duration_ms), attributes)
    if status_code >= 500:
        _instruments.request_errors.add(1, attributes)


def record_stage(stage: str, duration_ms: float) -> None:
    """Record how long one named pipeline stage took."""
    _instruments.stage_duration.record(_seconds(duration_ms), {"stage": stage})


def record_first_token(duration_ms: float, route: str) -> None:
    """Record the time from a chat request's arrival to its first visible token.

    route is the route that answered: hybrid, sql, summary, or multistep.
    """
    _instruments.first_token.record(_seconds(duration_ms), {"route": route})


def record_job_outcome(task: str, outcome: str) -> None:
    """Count one finished worker task, labelled with its task name and outcome."""
    _instruments.job_outcomes.add(1, {"task": task, "outcome": outcome})


def record_sufficiency(outcome: str) -> None:
    """Count one multihop passage check: 'enough', 'retried' (facts missing), or 'failed'."""
    _instruments.sufficiency_checks.add(1, {"outcome": outcome})


def record_provider_error(provider: str, error: BaseException) -> None:
    """Count one failed provider call. The kind is 'timeout' or 'error', never the message."""
    _instruments.provider_errors.add(1, {"provider": provider, "kind": error_kind(error)})


def record_provider_retry(provider: str) -> None:
    """Count one retry that was started after a rate-limit wait."""
    _instruments.provider_retries.add(1, {"provider": provider})


def record_rate_limited(provider: str) -> None:
    """Count one call the provider rejected for exceeding its rate limit."""
    _instruments.provider_rate_limited.add(1, {"provider": provider})


def record_query_route(route: str) -> None:
    """Count one question by its route (hybrid, sql, summary, multistep, off_topic, blocked)."""
    _instruments.query_routes.add(1, {"route": route})


def record_llm_usage(
    model: str, stage: str, input_tokens: int, output_tokens: int, cost_usd: float
) -> None:
    """Count one model call's tokens and cost by model and pipeline stage."""
    labels = {"model": model, "stage": stage}
    _instruments.llm_tokens.add(input_tokens, {**labels, "direction": "input"})
    _instruments.llm_tokens.add(output_tokens, {**labels, "direction": "output"})
    if cost_usd > 0:
        _instruments.llm_cost.add(cost_usd, labels)


def llm_cost_usd(
    input_tokens: float, output_tokens: float, input_price_per_mtok: float,
    output_price_per_mtok: float,
) -> float:
    """Return the cost of one call from prices per million tokens. Zero prices give zero cost."""
    return (
        input_tokens * input_price_per_mtok + output_tokens * output_price_per_mtok
    ) / TOKENS_PER_MILLION


def error_kind(error: BaseException) -> str:
    """Classify a provider failure as 'timeout' or 'error' for the error counter.

    A Vertex deadline arrives as HTTP 504 (SDK errors) or DeadlineExceeded (gRPC), and a call past
    its own timeout as a plain TimeoutError, httpx's timeout, or aiohttp's.
    """
    if isinstance(error, (TimeoutError, httpx.TimeoutException, aiohttp.ServerTimeoutError)):
        return "timeout"
    if isinstance(error, exceptions.DeadlineExceeded):
        return "timeout"
    return "timeout" if getattr(error, "code", None) in TIMEOUT_CODES else "error"


def _seconds(duration_ms: float) -> float:
    """Convert the milliseconds the callers measure into the seconds the instruments use."""
    return duration_ms / MS_PER_SECOND


def record_answer_outcome(route: str, outcome: str) -> None:
    """Count one finished answer by its route and outcome (answers.answer_outcome)."""
    _instruments.answer_outcomes.add(1, {"route": route, "outcome": outcome})


def record_ingest_path(path: str) -> None:
    """Count one indexed text document by its reader: layout, plain, ocr, or no_text."""
    _instruments.ingest_paths.add(1, {"path": path})


def record_summary_cache(hit: bool) -> None:
    """Count one stored-summary lookup as a hit or a miss."""
    _instruments.summary_cache.add(1, {"result": "hit" if hit else "miss"})


def record_table_query_failure(reason: str) -> None:
    """Count one failed table SQL attempt: guard, timeout, sql_error, not_found, or no_rows."""
    _instruments.table_query_failures.add(1, {"reason": reason})


# The QueryMesh agents. Labels are bounded sets: outcomes, node and worker names, status classes.


def record_agent_question(outcome: str, duration_ms: float, steps: int) -> None:
    """Count one research question and time it.

    The outcome is `answered`, the cap that ended it (`limited_by`), `blocked`, `not_research`,
    or `error` (the gateway's failure).
    """
    _instruments.agent_questions.add(1, {"outcome": outcome})
    _instruments.agent_question_duration.record(_seconds(duration_ms), {"outcome": outcome})
    _instruments.agent_question_steps.record(steps)


def record_agent_failure() -> None:
    """Count one research question that ended in an error, with no duration or steps."""
    _instruments.agent_questions.add(1, {"outcome": "error"})


def record_agent_node(node: str, outcome: str, duration_ms: float) -> None:
    """Time one graph node run; the outcome is `ok` or `error`."""
    attributes = {"node": node, "outcome": outcome}
    _instruments.agent_node_duration.record(_seconds(duration_ms), attributes)


def record_agent_worker(
    worker: str, skill: str, transport: str, outcome: str, duration_ms: float
) -> None:
    """Count and time one skill run on a worker; the outcome is `ok`, `budget`, or `error`."""
    attributes = {"worker": worker, "skill": skill, "transport": transport, "outcome": outcome}
    _instruments.agent_worker_calls.add(1, attributes)
    timing = {"worker": worker, "skill": skill}
    _instruments.agent_worker_duration.record(_seconds(duration_ms), timing)


def record_agent_http(service: str, operation: str, status: int | None, duration_ms: float) -> None:
    """Count and time one agent call to `rag` or `arxiv`; no status means a transport failure."""
    status_class = "transport" if status is None else f"{status // 100}xx"
    attributes = {"service": service, "operation": operation}
    _instruments.agent_http_calls.add(1, {**attributes, "status_class": status_class})
    _instruments.agent_http_duration.record(_seconds(duration_ms), attributes)


def record_agent_paper(status: str) -> None:
    """Count one paper's ingest outcome: ingested, skipped, failed, or timeout."""
    _instruments.agent_papers.add(1, {"status": status})


def record_agent_cache(result: str) -> None:
    """Count one answer cache event: hit, miss, stored, or not_stored."""
    _instruments.agent_cache.add(1, {"result": result})


# Scrape-time gauges: ingestion queue depth and corpus state.

CELERY_QUEUE = "celery"
DOCUMENT_STATUSES = ("queued", "processing", "ready", "failed")
# A scrape must not hang on a slow store: seconds to connect and to wait for a reply.
CONNECT_TIMEOUT_SECONDS = 2
DOCUMENTS_BY_STATUS_SQL = "SELECT status, count(*) AS count FROM documents GROUP BY status"
FRESHNESS_SQL = (
    "SELECT EXTRACT(EPOCH FROM now() - max(updated_at)) FROM documents WHERE status = 'ready'"
)



def register_api_gauges(settings: Settings) -> None:
    """Register the scrape-time gauges. Call once per process, after the meter provider is set.

    OpenTelemetry calls these callbacks (plain functions) on the metric reader's own thread at
    scrape time, never on the event loop, so they use the sync Redis and `Db` clients with short
    timeouts; the request path never calls them.
    """
    meter = otel_metrics.get_meter(METER_NAME)
    meter.create_observable_gauge(
        "rag_ingest_queue_depth", callbacks=[_queue_depth_callback(settings)], unit="{job}",
        description="Ingestion jobs waiting in the Celery queue.",
    )
    meter.create_observable_gauge(
        "rag_documents", callbacks=[_documents_callback(settings)], unit="{document}",
        description="Documents by status.",
    )
    meter.create_observable_gauge(
        "rag_index_freshness", callbacks=[_freshness_callback(settings)], unit="s",
        description="Seconds since the most recent document became ready.",
    )


def read_queue_depth(redis_url: str) -> int | None:
    """Return the number of jobs waiting in the ingestion queue, or None if Redis cannot answer."""
    try:
        client = redis.Redis.from_url(
            redis_url, socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
            socket_timeout=CONNECT_TIMEOUT_SECONDS,
        )
        try:
            return int(client.llen(CELERY_QUEUE))
        finally:
            client.close()
    except redis.RedisError:
        logger.warning("gauge_read_failed", gauge="queue_depth")
        return None


def read_document_counts(database_url: str) -> dict[str, int] | None:
    """Return the document count for each status, or None if PostgreSQL cannot answer."""
    try:
        with connect_db(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as db:
            rows = db.query(DOCUMENTS_BY_STATUS_SQL)
    except psycopg.Error:
        logger.warning("gauge_read_failed", gauge="documents")
        return None
    return {row["status"]: int(row["count"]) for row in rows}


def read_freshness_seconds(database_url: str) -> float | None:
    """Return the age in seconds of the newest ready document, or None when there is none."""
    try:
        with connect_db(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as db:
            age = db.query_value(FRESHNESS_SQL)
    except psycopg.Error:
        logger.warning("gauge_read_failed", gauge="index_freshness")
        return None
    return None if age is None else float(age)


def document_observations(counts: dict[str, int] | None) -> list[Observation]:
    """One observation per status, zero for statuses with no documents, so every series exists."""
    if counts is None:
        return []
    return [Observation(counts.get(status, 0), {"status": status}) for status in DOCUMENT_STATUSES]


def _queue_depth_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the queue depth gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        """Read the queue depth; no sample when Redis cannot answer."""
        depth = read_queue_depth(settings.redis_url)
        return [] if depth is None else [Observation(depth, {"queue": CELERY_QUEUE})]

    return callback


def _documents_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the documents-by-status gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        """Read the document counts by status."""
        return document_observations(read_document_counts(settings.database_url))

    return callback


def _freshness_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the index freshness gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        """Read the newest ready document's age; no sample when there is none."""
        seconds = read_freshness_seconds(settings.database_url)
        return [] if seconds is None else [Observation(seconds)]

    return callback


# Model-call token usage and cost, labeled with the pipeline stage.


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


async def astream_text(llm: LLM, prompt: str, stage: str) -> AsyncIterator[str]:
    """Stream one completion under a stage label as text pieces, without blocking.

    The stage is set only while the stream is created, as in stream_text: the usage event that
    reads it is emitted then.
    """
    with llm_stage(stage):
        stream = await llm.astream_complete(prompt)
    async for response in stream:
        if response.delta:
            yield response.delta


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


def _call_cost(
    settings: Settings, model: str, input_tokens: int, output_tokens: int, cached_tokens: int,
) -> float:
    """Return one call's USD cost; cached input tokens are billed at a fraction of the price."""
    saved = cached_tokens * (1 - settings.gemini_cached_input_price_factor)
    billed_input = max(0.0, input_tokens - saved)
    return llm_cost_usd(billed_input, output_tokens, *model_prices(settings, model))


def call_cost_usd(settings: Settings, model: str, raw: object) -> float:
    """Return the cost of a finished call from its raw response; 0 when it reports no tokens."""
    # Imported here for the same reason as in _record_end: rag.providers imports this module.
    from app.rag.providers.llm import cached_input_tokens, token_usage

    usage = token_usage(raw)
    if usage is None:
        return 0.0
    return _call_cost(settings, model, usage[0], usage[1], cached_input_tokens(raw))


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
        cost = _call_cost(get_settings(), model, input_tokens, output_tokens, cached_tokens)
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


_call_starts: dict[str, tuple[str, str, float]] = {}
_call_starts_lock = threading.Lock()


def _remember_start(event: LLMChatStartEvent | LLMCompletionStartEvent) -> None:
    """Keep the model, stage, and start time of a call under its span."""
    model = str((event.model_dict or {}).get("model", "")) or "unknown"
    with _call_starts_lock:
        _call_starts[str(event.span_id)] = (model, current_stage(), time.perf_counter())


def _record_end(event: LLMChatEndEvent | LLMCompletionEndEvent) -> None:
    """Record a finished call with the model and stage from its start event."""
    # Imported here: rag.providers imports this module, so a top-level import would be circular.
    from app.rag.providers.llm import cached_input_tokens, token_usage

    with _call_starts_lock:
        model, stage, started = _call_starts.pop(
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
