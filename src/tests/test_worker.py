"""Tests for the Celery worker wiring. The broker is never contacted."""

from app.workers.celery_app import celery_app
from app.workers.tasks import heartbeat


def test_heartbeat_task_is_registered() -> None:
    """The ingestion heartbeat task is registered under its stable name."""
    assert "ingestion.heartbeat" in celery_app.tasks


def test_heartbeat_returns_status_and_message() -> None:
    """Calling the task directly returns its status payload."""
    assert heartbeat("hello") == {"status": "ok", "message": "hello"}


def test_worker_keeps_json_logging() -> None:
    """Celery must not replace the JSON log setup with its default handler."""
    assert celery_app.conf.worker_hijack_root_logger is False


def test_summary_tree_task_is_registered() -> None:
    """The summary tree build runs as its own worker task."""
    from app.workers import tasks
    from app.workers.celery_app import celery_app

    assert tasks.SUMMARY_TREE_TASK_NAME in celery_app.tasks


def test_tree_queue_failure_does_not_fail_indexing(monkeypatch) -> None:
    """A broker error while queueing the tree build is logged, not raised."""
    from app.workers import tasks

    def broken(*args) -> None:
        raise ConnectionError("broker down")

    monkeypatch.setattr(tasks.build_summary_tree_task, "delay", broken)
    tasks._queue_summary_tree("d1", "c1")
