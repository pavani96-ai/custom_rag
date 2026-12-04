"""OpenTelemetry metrics: Prometheus when APP_MODE is local, Cloud Monitoring otherwise.

Instruments are module-level, as in the other project this follows. Labels are route templates,
stage names, status classes, and task outcomes only. Document, user, and conversation IDs never
become labels, so the number of series stays bounded.
"""

from typing import Any

import httpx
from opentelemetry import metrics as otel_metrics
from opentelemetry.metrics import Counter, Histogram, Meter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource

from app.config.settings import Settings, get_settings
from app.observability.logs import get_logger

METER_NAME = "rag"
CLOUD_EXPORT_INTERVAL_MS = 60_000
MS_PER_SECOND = 1000
TOKENS_PER_MILLION = 1_000_000

logger = get_logger(__name__)
_started = False


# Histogram buckets in seconds. The SDK defaults are sized for milliseconds, so they are set here.
REQUEST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
STAGE_BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
FIRST_TOKEN_BUCKETS = (0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 30)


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
            "rag_chat_first_token",
            unit="s",
            description="Time from chat request arrival to the first visible token, by route.",
        )
        self.job_outcomes: Counter = meter.create_counter(
            "rag_job_outcomes", description="Worker task outcomes by task name."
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
            "rag_llm_tokens", unit="{token}", description="Answer-model tokens by direction."
        )
        self.llm_cost: Counter = meter.create_counter(
            "rag_llm_cost", unit="USD", description="Answer-model spend from configured prices."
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
        "http.request.method": method,
        "http.route": route,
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
    """Count one question by the route it took: hybrid, sql, summary, multistep, or chat."""
    _instruments.query_routes.add(1, {"route": route})


def record_llm_usage(model: str, input_tokens: int, output_tokens: int) -> None:
    """Count answer-model tokens, and their cost when prices are configured in settings."""
    settings = get_settings()
    _instruments.llm_tokens.add(input_tokens, {"model": model, "direction": "input"})
    _instruments.llm_tokens.add(output_tokens, {"model": model, "direction": "output"})
    cost = llm_cost_usd(
        input_tokens,
        output_tokens,
        settings.gemini_input_price_per_mtok,
        settings.gemini_output_price_per_mtok,
    )
    if cost > 0:
        _instruments.llm_cost.add(cost, {"model": model})


def llm_cost_usd(
    input_tokens: int, output_tokens: int, input_price_per_mtok: float, output_price_per_mtok: float
) -> float:
    """Return the cost of one call from prices per million tokens. Zero prices give zero cost."""
    return (
        input_tokens * input_price_per_mtok + output_tokens * output_price_per_mtok
    ) / TOKENS_PER_MILLION


def error_kind(error: BaseException) -> str:
    """Classify a provider failure as 'timeout' or 'error' for the error counter."""
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    return "error"


def _seconds(duration_ms: float) -> float:
    """Convert the milliseconds the callers measure into the seconds the instruments use."""
    return duration_ms / MS_PER_SECOND
