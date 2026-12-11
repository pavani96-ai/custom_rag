"""Moving a collection to another embedding profile: profiles, the rebuild, search and routes.

No real Neo4j, Vertex or database is used.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api import embedding_change
from app.config.settings import get_settings
from app.db import embedding_profile
from app.rag.ingestion import embedding_migration
from app.rag.providers import profiles
from app.rag.retrieval import retrieval

pytestmark = pytest.mark.anyio

TARGET = "gemini-embedding-001:768"


class FakeStore:
    """Holds chunks without a target vector; records what the rebuild asks of the store."""

    def __init__(self, texts: list[str]) -> None:
        """Start with these chunks, none having the target vector."""
        self.missing = {f"c{n}": text for n, text in enumerate(texts)}
        self.index: tuple[str, str, int] | None = None
        self.written: dict[str, list[float]] = {}

    def ensure_vector_index(self, name: str, prop: str, dimension: int) -> None:
        """Record the index the rebuild creates."""
        self.index = (name, prop, dimension)

    def count_collection(self, collection_id: str) -> int:
        """Return the chunk count."""
        return len(self.missing) + len(self.written)

    def chunks_without(self, collection_id: str, prop: str, limit: int) -> list[tuple[str, str]]:
        """Return up to `limit` chunks that have no vector yet."""
        return list(self.missing.items())[:limit]

    def set_vectors(self, prop: str, rows: list[dict]) -> int:
        """Give each row's chunk its vector."""
        for row in rows:
            self.written[row["id"]] = row["embedding"]
            self.missing.pop(row["id"])
        return len(rows)


class FakeEmbedder:
    """One 2-number vector per text; counts calls."""

    def __init__(self, fail: bool = False) -> None:
        """Start with no calls; `fail` makes embedding raise."""
        self.calls: list[int] = []
        self.fail = fail

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a vector per text, or raise."""
        if self.fail:
            raise RuntimeError("provider down")
        self.calls.append(len(texts))
        return [[0.1, 0.2] for _ in texts]


def running_db() -> MagicMock:
    """A database whose collection has a running migration to TARGET."""
    db = MagicMock()
    db.query_one.return_value = {"target": TARGET, "status": "running"}
    return db


def test_profiles_name_their_property_and_index_and_refuse_unlisted_ones() -> None:
    """The default keeps `embedding`; a listed profile gets its own property and index."""
    settings = get_settings()
    base = profiles.profile_for(settings, "default")
    other = profiles.profile_for(settings, TARGET)
    assert (base.property, base.index) == ("embedding", "chunk_embedding")
    assert other.property == "embedding_gemini_embedding_001_768"
    assert other.index == "chunk_embedding_gemini_embedding_001_768" and other.dimension == 768
    with pytest.raises(ValueError):
        profiles.profile_for(settings, "evil-model:1")
    assert profiles.profile_for(settings, "evil-model:1", stored=True).dimension == 1


def test_the_rebuild_embeds_every_chunk_in_batches_then_switches_over() -> None:
    """All chunks get the new vector, in EMBED_BATCH_SIZE calls, and the profile is activated."""
    settings = get_settings().model_copy(update={"embed_batch_size": 2})
    db, store, embedder = running_db(), FakeStore(["a", "b", "c", "d", "e"]), FakeEmbedder()
    assert embedding_migration.migrate_collection(db, store, settings, "col", embedder) == 5
    assert embedder.calls == [2, 2, 1] and len(store.written) == 5
    assert store.index == (
        "chunk_embedding_gemini_embedding_001_768", "embedding_gemini_embedding_001_768", 768
    )
    last = db.execute.call_args_list[-1]
    assert "embedding_profile = %s" in last.args[0] and last.args[1] == (TARGET, "col")


def test_a_failed_rebuild_keeps_the_old_profile_and_is_marked_failed() -> None:
    """When embedding fails nothing is activated; the collection shows the failure."""
    db, store = running_db(), FakeStore(["a"])
    with pytest.raises(RuntimeError):
        embedding_migration.migrate_collection(
            db, store, get_settings(), "col", FakeEmbedder(fail=True)
        )
    statements = [call.args[0] for call in db.execute.call_args_list]
    assert not any("embedding_profile = %s" in text for text in statements)
    assert any("migration_status = %s" in text for text in statements)


def test_a_collection_with_no_running_migration_is_left_alone() -> None:
    """No target or a failed state: nothing is embedded."""
    db = MagicMock()
    db.query_one.return_value = {"target": None, "status": None}
    embedder = FakeEmbedder()
    store = FakeStore(["a"])
    assert embedding_migration.migrate_collection(db, store, get_settings(), "c", embedder) == 0
    assert embedder.calls == []


async def test_search_in_a_migrated_collection_uses_its_index_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vector branch embeds with the profile's model and queries its index."""
    seen: dict[str, object] = {}

    class Store:
        """Records the index each branch is given."""

        async def vector_search(self, embedding, cid, docs, top_k, index):  # type: ignore[no-untyped-def]
            """Record the call."""
            seen["index"], seen["vector"] = index, embedding
            return []

        async def keyword_search(self, *args):  # type: ignore[no-untyped-def]
            """No keyword hits."""
            return []

    class Query:
        """A profile embedder: one fixed vector."""

        def __init__(self, settings, task):  # type: ignore[no-untyped-def]
            """Remember the dimension it was built for."""
            seen["dimension"] = settings.embedding_dimension

        async def aembed(self, texts):  # type: ignore[no-untyped-def]
            """Return one vector."""
            return [[9.0]]

    monkeypatch.setattr(retrieval, "VertexEmbedder", Query)
    settings = get_settings().model_copy(update={"retrieval_graph_weight": 0.0})
    profile = profiles.profile_for(settings, TARGET)
    async def aembed(texts: list[str]) -> list[list[float]]:
        """The default embedder (the graph branch's), unused here."""
        return [[1.0]]

    default = SimpleNamespace(aembed=aembed)
    await retrieval.fused_search(
        Store(), default, "col", ["d"], 3, "q", settings, profile=profile
    )
    assert seen["index"] == profile.index and seen["vector"] == [9.0]
    assert seen["dimension"] == 768


async def test_changing_the_profile_checks_the_offer_the_current_one_and_busy_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """422 for an unlisted model, 409 for the current one, 409 while a document indexes."""
    settings, collection = get_settings(), uuid4()
    current = ["default"]

    async def profile_id(db, cid):  # type: ignore[no-untyped-def]
        """The collection's current profile."""
        return current[0]

    documents = [[]]

    async def listed(db, cid):  # type: ignore[no-untyped-def]
        """The collection's documents."""
        return documents[0]

    started = []

    async def start(db, cid, target):  # type: ignore[no-untyped-def]
        """Pretend to mark the rebuild as running."""
        started.append(target)
        return True

    queued = []
    monkeypatch.setattr(embedding_profile, "collection_profile_id", profile_id)
    monkeypatch.setattr(embedding_change, "list_documents", listed)
    monkeypatch.setattr(embedding_profile, "start_migration", start)
    monkeypatch.setattr(embedding_change.migrate_embeddings_task, "delay", queued.append)
    monkeypatch.setattr(embedding_change, "embedding_state", lambda *a: _done())
    for wanted, code in (("evil:1", 422), ("default", 409)):
        with pytest.raises(HTTPException) as caught:
            await embedding_change.change_embedding_profile(None, settings, collection, wanted)
        assert caught.value.status_code == code
    documents[0] = [SimpleNamespace(status="processing")]
    with pytest.raises(HTTPException) as busy:
        await embedding_change.change_embedding_profile(None, settings, collection, TARGET)
    assert busy.value.status_code == 409 and queued == []
    documents[0] = [SimpleNamespace(status="ready")]
    await embedding_change.change_embedding_profile(None, settings, collection, TARGET)
    assert started == [TARGET] and queued == [str(collection)]


async def _done() -> str:
    """Stand in for the state read."""
    return "state"


async def test_documents_wait_while_a_rebuild_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Indexing is refused with 409 only while the collection's migration is running."""
    state = [True]

    async def migrating(db: object, collection_id: object) -> bool:
        """Report the pretend state."""
        return state[0]

    monkeypatch.setattr(embedding_profile, "is_migrating", migrating)
    with pytest.raises(HTTPException) as caught:
        await embedding_change.refuse_while_migrating(None, uuid4())
    assert caught.value.status_code == 409
    state[0] = False
    await embedding_change.refuse_while_migrating(None, uuid4())


async def test_a_stalled_rebuild_counts_as_failed_and_can_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reads share one stale rule: a running rebuild with an old stamp is not alive."""
    monkeypatch.undo()  # the autouse fixture fakes is_migrating; this test needs the real one
    sent: list[tuple[str, tuple]] = []

    class FakeDb:
        """Records the SQL and returns what the test sets."""

        async def execute(self, sql: str, params: tuple) -> int:
            """Record the update and report one row changed."""
            sent.append((sql, params))
            return 1

        async def query_value(self, sql: str, params: tuple) -> str:
            """Record the read and report the stalled rebuild as the database would."""
            sent.append((sql, params))
            return "failed"

    stale = get_settings().embedding_migration_stale_s
    collection = uuid4()
    assert await embedding_profile.start_migration(FakeDb(), collection, TARGET)
    assert not await embedding_profile.is_migrating(FakeDb(), collection)
    assert sent[0][1] == (TARGET, "running", collection, stale)
    assert "make_interval" in sent[0][0] and "make_interval" in sent[1][0]
    assert sent[1][1] == (stale, collection)
