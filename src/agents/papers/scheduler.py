"""The daily arXiv fetch (milestone 2): a Celery app whose beat runs `arxiv_daily` once a day.

`celery -A agents.papers.scheduler worker --beat` (Compose service `arxiv-daily`) lists the new
papers of every ARXIV_CATEGORIES category, ingests each one not in the registry, and logs the
counts.
A failed paper is recorded with its error and the next one still runs. The same beat runs
`ingest_queue` every AGENT_QUEUE_POLL_SECONDS: it ingests the papers questions queued
(`agents/pending.py`). One worker process runs both, so a long daily fetch delays the queue.
"""

import asyncio
from datetime import UTC, datetime, timedelta

import structlog
from celery import Celery
from celery.schedules import crontab
from celery.signals import setup_logging

from agents.interfaces.ingest_cli import run
from agents.papers.arxiv.feed import ArxivError
from agents.papers.ingestion import IngestOutcome
from agents.papers.pending import ingest_pending
from app.config.settings import Settings, get_settings
from app.observability import configure_logging
from app.observability.tracing import configure_tracing

logger = structlog.get_logger(__name__)

TASK_NAME = "agents.arxiv_daily"
QUEUE_TASK_NAME = "agents.ingest_queue"
AGENTS_QUEUE = "agents"


def count_by_status(outcomes: list[IngestOutcome]) -> dict[str, int]:
    """Count the outcomes of a run by status."""
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    return counts


def create_scheduler(settings: Settings) -> Celery:
    """Build the Celery app with the daily schedule from settings."""
    app = Celery("agents", broker=settings.redis_url, backend=settings.redis_url)
    app.conf.worker_hijack_root_logger = False
    # Its own queue: the RAG worker shares this Redis and would take (and discard) these tasks
    # from the default queue.
    app.conf.task_default_queue = AGENTS_QUEUE
    app.conf.beat_schedule = {
        "arxiv-daily": {
            "task": TASK_NAME,
            "schedule": crontab(
                hour=settings.arxiv_daily_hour_utc, minute=settings.arxiv_daily_minute_utc
            ),
        },
        # A run the busy worker has not started by the next beat is dropped, not piled up.
        "ingest-queue": {
            "task": QUEUE_TASK_NAME,
            "schedule": settings.agent_queue_poll_seconds,
            "options": {"expires": settings.agent_queue_poll_seconds},
        },
    }
    return app


scheduler = create_scheduler(get_settings())


@setup_logging.connect
def use_json_logging(**_kwargs: object) -> None:
    """Replace Celery's default log setup with JSON logging."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.google_cloud_project)
    configure_tracing("agents-scheduler")


def fetch_category(category: str, settings: Settings) -> dict[str, int]:
    """Ingest one category's new papers and return its counts; an arXiv failure is counted."""
    since = datetime.now(UTC) - timedelta(days=settings.arxiv_lookback_days)
    try:
        outcomes = asyncio.run(
            run(settings.rag_collection_id, category, since, settings.max_papers_per_run, settings)
        )
    except ArxivError as exc:
        logger.error("arxiv_daily_category_failed", category=category, error=str(exc))
        return {"arxiv_error": 1}
    return count_by_status(outcomes)


@scheduler.task(name=TASK_NAME)
def arxiv_daily() -> dict[str, dict[str, int]]:
    """Fetch and ingest the new papers of every configured category; return counts per category."""
    settings = get_settings()
    if settings.rag_collection_id is None:
        logger.error("arxiv_daily_no_collection")
        return {}
    categories = settings.arxiv_categories
    result = {category: fetch_category(category, settings) for category in categories}
    logger.info("arxiv_daily_finished", categories=len(result))
    return result


@scheduler.task(name=QUEUE_TASK_NAME)
def ingest_queue() -> dict[str, int]:
    """Ingest the papers questions queued; return the count of each outcome status."""
    outcomes = asyncio.run(ingest_pending(get_settings()))
    return count_by_status(outcomes)
