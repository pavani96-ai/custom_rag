"""Ingestion Celery tasks: heartbeat and the per-document indexing job."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager

from app.api import collection_delete
from app.config.settings import Settings, get_settings
from app.db import embedding_profile
from app.db.database import Db, connect_db
from app.observability.logs import get_logger
from app.observability.metrics import record_job_outcome
from app.observability.tracing import job_trace
from app.rag.ingestion import embedding_migration
from app.rag.ingestion.graph_build import build_document_graph
from app.rag.ingestion.indexing import IndexJob, index_document
from app.rag.providers import profiles
from app.rag.providers.embedder import VertexEmbedder
from app.rag.storage.chunk_store import ChunkStore
from app.rag.storage.document_storage import build_storage
from app.rag.structured.table_ingest import is_table_file
from app.workers.celery_app import celery_app

logger = get_logger(__name__)
INDEX_TASK_NAME = "ingestion.index_document"
GRAPH_TASK_NAME = "ingestion.build_graph"
EXPIRE_TASK_NAME = "ingestion.expire_collections"
MIGRATE_TASK_NAME = "ingestion.migrate_embeddings"


@celery_app.task(name="ingestion.heartbeat")
def heartbeat(message: str = "ok") -> dict[str, str]:
    """Log a heartbeat so the JSON logs and Flower show the worker is running."""
    logger.info("ingestion_heartbeat", message=message)
    return {"status": "ok", "message": message}


@celery_app.task(name=EXPIRE_TASK_NAME)
def expire_collections() -> int:
    """Delete collections older than the retention (daily, from the worker's beat)."""
    return asyncio.run(collection_delete.purge_expired(get_settings()))


@celery_app.task(name=MIGRATE_TASK_NAME)
def migrate_embeddings_task(collection_id: str) -> int:
    """Rebuild the collection's vectors under its migration target, then switch it over."""
    settings = get_settings()
    metadata = {"collection_id": collection_id}
    with (
        job_trace("migrate-embeddings", {}, metadata=metadata) as trace,
        _task_clients(settings) as (db, store),
    ):
        written = embedding_migration.migrate_collection(db, store, settings, collection_id)
        trace.finish({"chunks": written})
    return written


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
            _task_clients(settings) as (db, store),
        ):
            _lock_document(db, document_id)
            store.ensure_indexes()
            profile = profiles.profile_for(
                settings, embedding_profile.collection_profile_id_sync(db, collection_id), True
            )
            chunk_count = index_document(
                db=db, storage=build_storage(settings),
                embedder=VertexEmbedder(
                    profiles.settings_for(settings, profile), "document", profile.property
                ),
                store=store, job=job, settings=settings,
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
            _task_clients(settings) as (db, store),
        ):
            _lock_document(db, document_id)
            outcome = build_document_graph(store, settings, document_id, collection_id)
            trace.finish({"outcome": outcome})
    except Exception:
        logger.exception("graph_build_failed", document_id=document_id)
        record_job_outcome(GRAPH_TASK_NAME, "raised")
        raise
    record_job_outcome(GRAPH_TASK_NAME, "completed")
    return outcome


@contextmanager
def _task_clients(settings: Settings) -> Iterator[tuple[Db, ChunkStore]]:
    """Open the database and chunk store connections for one task and close them on exit."""
    with connect_db(settings.database_url) as db:
        store = ChunkStore.connect(settings, settings.neo4j_worker_timeout_s)
        try:
            yield db, store
        finally:
            store.close()


def _lock_document(db: Db, document_id: str) -> None:
    """Serialize workers for one document until the task connection closes."""
    db.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (document_id,))
