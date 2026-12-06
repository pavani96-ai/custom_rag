"""Ingestion Celery tasks: heartbeat and the per-document indexing job."""

from collections.abc import Iterator
from contextlib import closing, contextmanager

import psycopg
from opensearchpy import OpenSearch

from app.config.settings import Settings, get_settings
from app.observability import get_logger
from app.observability.langfuse_tracing import job_trace
from app.observability.metrics import record_job_outcome
from app.rag.graph.build import build_document_graph
from app.rag.ingestion.indexing import IndexJob, index_document
from app.rag.providers.embedder import JinaEmbedder
from app.rag.storage.document_storage import build_storage
from app.rag.summary_tree.runner import build_document_tree
from app.workers.celery_app import celery_app

logger = get_logger(__name__)
INDEX_TASK_NAME = "ingestion.index_document"
SUMMARY_TREE_TASK_NAME = "ingestion.build_summary_tree"
GRAPH_TASK_NAME = "ingestion.build_graph"


@celery_app.task(name="ingestion.heartbeat")
def heartbeat(message: str = "ok") -> dict[str, str]:
    """Log a heartbeat so the JSON logs and Flower show the worker is running."""
    logger.info("ingestion_heartbeat", message=message)
    return {"status": "ok", "message": message}


@celery_app.task(name="ingestion.index_document")
def index_document_task(
    job_id: str,
    document_id: str,
    collection_id: str,
    workspace_id: str,
    filename: str,
    storage_key: str,
) -> int:
    """Index one stored document. Connections are opened per task and closed on exit."""
    settings = get_settings()
    job = IndexJob(job_id, document_id, collection_id, workspace_id, filename, storage_key)
    metadata = {"collection_id": collection_id, "document_id": document_id, "job_id": job_id}
    try:
        with (
            job_trace("index-document", {"filename": filename}, metadata=metadata) as trace,
            _task_clients(settings) as (conn, search),
        ):
            _lock_document(conn, document_id)
            chunk_count = index_document(
                conn=conn,
                storage=build_storage(settings),
                embedder=JinaEmbedder(settings, "retrieval.passage"),
                search=search,
                job=job,
                settings=settings,
            )
            trace.finish({"chunks": chunk_count})
    except Exception:
        record_job_outcome(INDEX_TASK_NAME, "raised")
        raise
    record_job_outcome(INDEX_TASK_NAME, "completed")
    if chunk_count:
        _queue_summary_tree(document_id, collection_id)
        _queue_graph(document_id, collection_id, settings)
    return chunk_count


def _queue_graph(document_id: str, collection_id: str, settings: Settings) -> None:
    """Queue the document's graph build when GRAPH_ENABLED. A broker error is logged, not raised."""
    if not settings.graph_enabled:
        return
    try:
        build_graph_task.delay(document_id, collection_id)
    except Exception:
        logger.exception("graph_queue_failed", document_id=document_id)


@celery_app.task(
    name=GRAPH_TASK_NAME,
    soft_time_limit=get_settings().graph_build_timeout_s,
    autoretry_for=(OSError,),  # a network blip (DNS, reset): the rebuild starts clean
    retry_backoff=30,
    max_retries=2,
)
def build_graph_task(document_id: str, collection_id: str) -> str:
    """Build one ready document's knowledge graph in the background (after indexing)."""
    settings = get_settings()
    metadata = {"collection_id": collection_id, "document_id": document_id}
    try:
        with (
            job_trace("graph-build", {}, metadata=metadata) as trace,
            _task_clients(settings) as (conn, search),
        ):
            _lock_document(conn, document_id)
            outcome = build_document_graph(search, settings, document_id, collection_id)
            trace.finish({"outcome": outcome})
    except Exception:
        logger.exception("graph_build_failed", document_id=document_id)
        record_job_outcome(GRAPH_TASK_NAME, "raised")
        raise
    record_job_outcome(GRAPH_TASK_NAME, "completed")
    return outcome


def _queue_summary_tree(document_id: str, collection_id: str) -> None:
    """Queue the document's summary tree build. A broker error is logged, not raised: the
    document is already indexed, and `make summary-trees` can queue the build again."""
    try:
        build_summary_tree_task.delay(document_id, collection_id)
    except Exception:
        logger.exception("summary_tree_queue_failed", document_id=document_id)


@celery_app.task(name=SUMMARY_TREE_TASK_NAME)
def build_summary_tree_task(document_id: str, collection_id: str) -> str:
    """Build one ready document's summary tree in the background (after indexing)."""
    settings = get_settings()
    metadata = {"collection_id": collection_id, "document_id": document_id}
    try:
        with (
            job_trace("summary-tree", {}, metadata=metadata) as trace,
            _task_clients(settings) as (conn, search),
        ):
            _lock_document(conn, document_id)
            outcome = build_document_tree(conn, search, settings, document_id, collection_id)
            trace.finish({"outcome": outcome})
    except Exception:
        logger.exception("summary_tree_failed", document_id=document_id)
        record_job_outcome(SUMMARY_TREE_TASK_NAME, "raised")
        raise
    record_job_outcome(SUMMARY_TREE_TASK_NAME, "completed")
    return outcome


@contextmanager
def _task_clients(settings: Settings) -> Iterator[tuple[psycopg.Connection, OpenSearch]]:
    """Open the database and search connections for one task and close them on exit."""
    with (
        psycopg.connect(settings.database_url, autocommit=True) as conn,
        closing(OpenSearch(hosts=[settings.opensearch_url], timeout=60)) as search,
    ):
        yield conn, search


def _lock_document(conn: psycopg.Connection, document_id: str) -> None:
    """Serialize workers for one document until the task connection closes."""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (document_id,))
