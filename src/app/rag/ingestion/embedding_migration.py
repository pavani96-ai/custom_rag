"""Rebuild a collection's vectors under another embedding profile (owner, 2026-12-11).

The new vectors go on the same chunk nodes under their own property and vector index, so chunk
IDs, text, citations and graph links do not change, and the old profile keeps answering until the
last chunk has its new vector. Then one statement switches the collection over. Runs in the
Celery worker (sync); a failure keeps the old profile and shows the rebuild as failed.
"""

from app.config.settings import Settings
from app.db import embedding_profile
from app.db.database import Db
from app.observability.logs import get_logger
from app.rag.providers import profiles
from app.rag.providers.embedder import Embedder, VertexEmbedder
from app.rag.storage.chunk_store import ChunkStore

logger = get_logger(__name__)


def migrate_collection(
    db: Db, store: ChunkStore, settings: Settings, collection_id: str,
    embedder: Embedder | None = None,
) -> int:
    """Give every chunk of the collection a vector under its migration target; return the count.

    Does nothing (returns 0) when the collection has no running migration. The embedder is
    built from the target profile unless a test passes one.
    """
    row = db.query_one(
        "SELECT migration_target AS target, migration_status AS status FROM collections "
        "WHERE id = %s", (collection_id,),
    )
    if not row or row["status"] != embedding_profile.RUNNING or not row["target"]:
        return 0
    target = profiles.profile_for(settings, row["target"])
    embedder = embedder or VertexEmbedder(
        profiles.settings_for(settings, target), "document", target.property
    )
    try:
        written = _fill(db, store, settings, collection_id, target, embedder)
        embedding_profile.activate(db, collection_id, target.profile_id)
    except Exception:
        logger.exception("embedding_migration_failed", collection_id=collection_id)
        embedding_profile.mark_failed(db, collection_id)
        raise
    logger.info("embedding_migration_done", collection_id=collection_id, chunks=written)
    return written


def _fill(
    db: Db, store: ChunkStore, settings: Settings, collection_id: str,
    target: profiles.EmbeddingProfile, embedder: Embedder,
) -> int:
    """Embed the chunks that lack the target vector, a batch at a time, until none is left."""
    store.ensure_vector_index(target.index, target.property, target.dimension)
    embedding_profile.set_total(db, collection_id, store.count_collection(collection_id))
    written = 0
    while batch := store.chunks_without(collection_id, target.property, settings.embed_batch_size):
        vectors = embedder.embed([text for _, text in batch])
        rows = [
            {"id": chunk_id, "embedding": vector}
            for (chunk_id, _), vector in zip(batch, vectors, strict=True)
        ]
        store.set_vectors(target.property, rows)
        written += len(rows)
        embedding_profile.add_progress(db, collection_id, len(rows))
    return written
