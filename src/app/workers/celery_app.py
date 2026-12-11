"""Celery application shared by the worker and Flower."""

from typing import Any

from billiard.process import current_process
from celery import Celery, signals
from celery.schedules import crontab

from app.config.settings import get_settings
from app.observability import get_logger, start_log_context, tracing
from app.observability.metrics import install_usage_logging, setup_metrics

logger = get_logger(__name__)


def create_celery() -> Celery:
    """Build the Celery app using Redis as broker and result backend."""
    settings = get_settings()
    app = Celery(
        "rag", broker=settings.redis_url, backend=settings.redis_url, include=["app.workers.tasks"],
    )
    app.conf.worker_hijack_root_logger = False
    app.conf.task_track_started = True
    # Daily at 03:00 UTC (the worker runs with --beat): delete collections past the retention.
    app.conf.beat_schedule = {
        "expire-collections": {
            "task": "ingestion.expire_collections", "schedule": crontab(hour=3, minute=0),
        },
    }
    return app


celery_app = create_celery()


@signals.setup_logging.connect
def use_json_logging(**_kwargs: Any) -> None:
    """Keep Celery's own log setup off (logging is already JSON) and start tracing."""
    tracing.configure_tracing("rag-worker")


@signals.worker_process_init.connect
def start_child_metrics(**_kwargs: Any) -> None:
    """Install metrics inside each pool child. Children do not share memory with the parent.

    Local mode gives each child its own Prometheus port: the base port plus the child's pool
    index, so the children's counters are all visible to Prometheus.
    """
    settings = get_settings()
    setup_metrics("rag-worker", port=settings.metrics_port + _pool_index())
    install_usage_logging()
    # Per child: the Langfuse exporter's background thread does not survive the fork.
    tracing.configure_langfuse(settings)


@signals.task_postrun.connect
def send_task_trace(**_kwargs: Any) -> None:
    """Send the finished task's trace now; a child can be replaced right after a task."""
    tracing.flush_langfuse()


@signals.worker_process_shutdown.connect
def stop_child_tracing(**_kwargs: Any) -> None:
    """Send traces still queued when a pool child exits."""
    tracing.shutdown_langfuse()


def _pool_index() -> int:
    """Return this child's index in the pool, or 0 when Celery does not report one."""
    index = getattr(current_process(), "index", None)
    return index if isinstance(index, int) else 0


@signals.task_prerun.connect
def bind_job_context(task_id: str | None = None, task: Any = None, **_kwargs: Any) -> None:
    """Attach the job ID and task name to every log line from this task."""
    start_log_context(job_id=task_id, task_name=getattr(task, "name", None))
