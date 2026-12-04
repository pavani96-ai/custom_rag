"""Gauges the API reads when Prometheus scrapes it: ingestion queue depth and corpus state.

Counters only see events that happened in this process, so state that lives in Redis or
PostgreSQL is read at scrape time instead. A read that fails produces no sample for that scrape,
so the dashboards show a gap rather than a made-up zero.
"""

from collections.abc import Callable

import psycopg
import redis
from opentelemetry import metrics as otel_metrics
from opentelemetry.metrics import CallbackOptions, Observation

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.observability.metrics import METER_NAME

CELERY_QUEUE = "celery"
DOCUMENT_STATUSES = ("queued", "processing", "ready", "failed")
CONNECT_TIMEOUT_SECONDS = 2
DOCUMENTS_BY_STATUS_SQL = "SELECT status, count(*) FROM documents GROUP BY status"
FRESHNESS_SQL = (
    "SELECT EXTRACT(EPOCH FROM now() - max(updated_at)) FROM documents WHERE status = 'ready'"
)

logger = get_logger(__name__)


def register_api_gauges(settings: Settings) -> None:
    """Register the scrape-time gauges. Call once per process, after the meter provider is set."""
    meter = otel_metrics.get_meter(METER_NAME)
    meter.create_observable_gauge(
        "rag_ingest_queue_depth",
        callbacks=[_queue_depth_callback(settings)],
        unit="{job}",
        description="Ingestion jobs waiting in the Celery queue.",
    )
    meter.create_observable_gauge(
        "rag_documents",
        callbacks=[_documents_callback(settings)],
        unit="{document}",
        description="Documents by status.",
    )
    meter.create_observable_gauge(
        "rag_index_freshness",
        callbacks=[_freshness_callback(settings)],
        unit="s",
        description="Seconds since the most recent document became ready.",
    )


def read_queue_depth(redis_url: str) -> int | None:
    """Return the number of jobs waiting in the ingestion queue, or None if Redis cannot answer."""
    try:
        client = redis.Redis.from_url(
            redis_url, socket_connect_timeout=CONNECT_TIMEOUT_SECONDS, socket_timeout=2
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
        with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
            rows = conn.execute(DOCUMENTS_BY_STATUS_SQL).fetchall()
    except psycopg.Error:
        logger.warning("gauge_read_failed", gauge="documents")
        return None
    return {status: int(count) for status, count in rows}


def read_freshness_seconds(database_url: str) -> float | None:
    """Return the age in seconds of the newest ready document, or None when there is none."""
    try:
        with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
            row = conn.execute(FRESHNESS_SQL).fetchone()
    except psycopg.Error:
        logger.warning("gauge_read_failed", gauge="index_freshness")
        return None
    if row is None or row[0] is None:
        return None
    return float(row[0])


def document_observations(counts: dict[str, int] | None) -> list[Observation]:
    """One observation per status, zero for statuses with no documents, so every series exists."""
    if counts is None:
        return []
    return [Observation(counts.get(status, 0), {"status": status}) for status in DOCUMENT_STATUSES]


def _queue_depth_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the queue depth gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        depth = read_queue_depth(settings.redis_url)
        return [] if depth is None else [Observation(depth, {"queue": CELERY_QUEUE})]

    return callback


def _documents_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the documents-by-status gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        return document_observations(read_document_counts(settings.database_url))

    return callback


def _freshness_callback(settings: Settings) -> Callable[[CallbackOptions], list[Observation]]:
    """Build the scrape-time callback for the index freshness gauge."""

    def callback(_options: CallbackOptions) -> list[Observation]:
        seconds = read_freshness_seconds(settings.database_url)
        return [] if seconds is None else [Observation(seconds)]

    return callback
