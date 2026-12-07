"""Ingestion Celery tasks: heartbeat and the per-document indexing job."""

from collections.abc import Iterator
from contextlib import contextmanager

from opensearchpy import OpenSearch

from app.config.settings import Settings, get_settings
from app.db.database import Db, connect_db
from app.observability import get_logger
from app.observability.langfuse_tracing import job_trace
from app.observability.metrics import record_job_outcome
from app.rag.graph.build import build_document_graph
from app.rag.graph.collection_communities import build_collection_communities
from app.rag.ingestion.indexing import IndexJob, index_document
from app.rag.providers.embedder import JinaEmbedder
from app.rag.storage.document_storage import build_storage
from app.rag.storage.vectorstore import search_client
from app.rag.structured.parse import is_table_file
from app.workers.celery_app import celery_app

logger = get_logger(__name__)
INDEX_TASK_NAME = "ingestion.index_document"
GRAPH_TASK_NAME = "ingestion.build_graph"
COMMUNITIES_TASK_NAME = "ingestion.build_collection_communities"


@celery_app.task(name="ingestion.heartbeat")
def heartbeat(message: str = "ok") -> dict[str, str]:
    """Log a heartbeat so the JSON logs and Flower show the worker is running."""
    logger.info("ingestion_heartbeat", message=message)
    return {"status": "ok", "message": message}


@celery_app.task(name="ingestion.index_document")
def index_document_task(
    job_id: str, document_id: str, collection_id: str, workspace_id: str, filename: str,
    storage_key: str,
) -> int:
    """Index one stored document. Connections are opened per task and closed on exit."""
    settings = get_settings()
    job = IndexJob(job_id, document_id, collection_id, workspace_id, filename, storage_key)
    metadata = {"collection_id": collection_id, "document_id": document_id, "job_id": job_id}
    try:
        with (
            job_trace("index-document", {"filename": filename}, metadata=metadata) as trace,
            _task_clients(settings) as (db, search),
        ):
            _lock_document(db, document_id)
            chunk_count = index_document(
                db=db, storage=build_storage(settings),
                embedder=JinaEmbedder(settings, "retrieval.passage"), search=search, job=job,
                settings=settings,
            )
            trace.finish({"chunks": chunk_count})
    except Exception:
        record_job_outcome(INDEX_TASK_NAME, "raised")
        raise
    record_job_outcome(INDEX_TASK_NAME, "completed")
    if chunk_count and not is_table_file(storage_key):  # table chunks never go to the graph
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
    retry_backoff=get_settings().worker_retry_backoff_s,
    max_retries=get_settings().worker_task_retries,
)
def build_graph_task(document_id: str, collection_id: str) -> str:
    """Build one ready document's knowledge graph in the background (after indexing)."""
    settings = get_settings()
    metadata = {"collection_id": collection_id, "document_id": document_id}
    try:
        with (
            job_trace("graph-build", {}, metadata=metadata) as trace,
            _task_clients(settings) as (db, search),
        ):
            _lock_document(db, document_id)
            outcome = build_document_graph(search, settings, document_id, collection_id)
            trace.finish({"outcome": outcome})
    except Exception:
        logger.exception("graph_build_failed", document_id=document_id)
        record_job_outcome(GRAPH_TASK_NAME, "raised")
        raise
    record_job_outcome(GRAPH_TASK_NAME, "completed")
    _queue_communities(collection_id, settings)
    return outcome


def _queue_communities(collection_id: str, settings: Settings) -> None:
    """Queue the collection's community rebuild when the broad route is on (errors logged)."""
    if not settings.graph_broad_route:
        return
    try:
        build_collection_communities_task.apply_async(
            (collection_id,), countdown=settings.graph_communities_delay_s
        )
    except Exception:
        logger.exception("communities_queue_failed", collection_id=collection_id)


@celery_app.task(
    name=COMMUNITIES_TASK_NAME, soft_time_limit=get_settings().graph_build_timeout_s,
    autoretry_for=(OSError,), retry_backoff=get_settings().worker_retry_backoff_s,
    max_retries=get_settings().worker_task_retries,
)
def build_collection_communities_task(collection_id: str) -> str:
    """Rebuild the collection's community reports (broad route) unless its graphs are unchanged.

    One rebuild runs per collection at a time; a queued one then finds the reports current.
    """
    settings = get_settings()
    try:
        with (
            job_trace("graph-communities", {}, metadata={"collection_id": collection_id}) as trace,
            _task_clients(settings) as (db, search),
        ):
            _lock_document(db, f"communities:{collection_id}")
            outcome = build_collection_communities(search, settings, collection_id)
            trace.finish({"outcome": outcome})
    except Exception:
        logger.exception("graph_communities_failed", collection_id=collection_id)
        record_job_outcome(COMMUNITIES_TASK_NAME, "raised")
        raise
    record_job_outcome(COMMUNITIES_TASK_NAME, "completed")
    return outcome


@contextmanager
def _task_clients(settings: Settings) -> Iterator[tuple[Db, OpenSearch]]:
    """Open the database and search connections for one task and close them on exit."""
    with (
        connect_db(settings.database_url) as db,
        search_client(settings, settings.opensearch_worker_timeout_s) as search,
    ):
        yield db, search


def _lock_document(db: Db, document_id: str) -> None:
    """Serialize workers for one key (a document, or a collection's communities) until the
    task connection closes."""
    db.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (document_id,))
