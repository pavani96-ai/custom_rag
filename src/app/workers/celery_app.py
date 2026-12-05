"""Celery application shared by the worker and Flower."""

from typing import Any

import structlog
from billiard.process import current_process
from celery import Celery
from celery.signals import (
    setup_logging,
    task_postrun,
    task_prerun,
    worker_process_init,
    worker_process_shutdown,
)

from app.config.settings import get_settings
from app.observability import configure_logging, get_logger
from app.observability.langfuse_tracing import (
    configure_langfuse,
    flush_langfuse,
    shutdown_langfuse,
)
from app.observability.llm_usage import install_usage_logging
from app.observability.metrics import setup_metrics
from app.observability.tracing import configure_tracing

logger = get_logger(__name__)


def create_celery() -> Celery:
    """Build the Celery app using Redis as broker and result backend."""
    settings = get_settings()
    app = Celery(
        "rag",
        broker=settings.redis_url,
        backend=settings.redis_url,
        include=["app.workers.tasks"],
    )
    app.conf.worker_hijack_root_logger = False
    app.conf.task_track_started = True
    return app


celery_app = create_celery()


@setup_logging.connect
def use_json_logging(**_kwargs: Any) -> None:
    """Replace Celery's default log setup with JSON logging."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.google_cloud_project)
    configure_tracing("rag-worker")


@worker_process_init.connect
def start_child_metrics(**_kwargs: Any) -> None:
    """Install metrics inside each pool child. Children do not share memory with the parent.

    Local mode gives each child its own Prometheus port: the base port plus the child's pool
    index, so the children's counters are all visible to Prometheus.
    """
    settings = get_settings()
    setup_metrics("rag-worker", port=settings.metrics_port + _pool_index())
    install_usage_logging()
    # Per child: the Langfuse exporter's background thread does not survive the fork.
    configure_langfuse(settings)


@task_postrun.connect
def send_task_trace(**_kwargs: Any) -> None:
    """Send the finished task's trace now; a child can be replaced right after a task."""
    flush_langfuse()


@worker_process_shutdown.connect
def stop_child_tracing(**_kwargs: Any) -> None:
    """Send traces still queued when a pool child exits."""
    shutdown_langfuse()


def _pool_index() -> int:
    """Return this child's index in the pool, or 0 when Celery does not report one."""
    index = getattr(current_process(), "index", None)
    return index if isinstance(index, int) else 0


@task_prerun.connect
def bind_job_context(task_id: str | None = None, task: Any = None, **_kwargs: Any) -> None:
    """Attach the job ID and task name to every log line from this task."""
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(job_id=task_id, task_name=getattr(task, "name", None))
