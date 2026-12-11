"""The Neo4j chunk store: query text, scoped search growth, writes, and deletes (fake driver)."""

from typing import Any

import pytest
from neo4j.exceptions import ClientError

from app.config.settings import Settings
from app.rag.storage import chunk_store
from app.rag.storage.chunk_store import (
    AsyncChunkStore,
    ChunkStore,
    candidate_sizes,
    chunk_row,
    lucene_query,
)


class FakeRecord:
    """A Neo4j record: data() returns its row."""

    def __init__(self, row: dict[str, Any]) -> None:
        """Keep the row."""
        self.row = row

    def data(self) -> dict[str, Any]:
        """Return the row as a dict."""
        return self.row


class FakeDriver:
    """Records each statement and its parameters; answers from a queue of row lists."""

    def __init__(self, answers: list[list[dict[str, Any]]] | None = None) -> None:
        """Start with the rows to return, one list per statement (empty rows when it runs out)."""
        self.answers = list(answers or [])
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.timeouts: list[float | None] = []
        self.closed = False

    def _answer(self, query: Any, params: dict[str, Any]) -> tuple[list[FakeRecord], None, None]:
        """Record the call and return the next answer."""
        self.calls.append((query.text, params))
        self.timeouts.append(query.timeout)
        rows = self.answers.pop(0) if self.answers else []
        return [FakeRecord(row) for row in rows], None, None

    def execute_query(self, query: Any, params: dict[str, Any]) -> Any:
        """Sync execute_query."""
        return self._answer(query, params)

    def close(self) -> None:
        """Mark the driver closed."""
        self.closed = True


class FakeAsyncDriver(FakeDriver):
    """The same driver with coroutine methods."""

    async def execute_query(self, query: Any, params: dict[str, Any]) -> Any:  # type: ignore[override]
        """Async execute_query."""
        return self._answer(query, params)

    async def close(self) -> None:  # type: ignore[override]
        """Mark the driver closed."""
        self.closed = True


def make_settings(**overrides: Any) -> Settings:
    """Return settings with small search limits for the tests."""
    values = {"chunk_search_oversample": 2, "chunk_search_max_candidates": 16}
    return Settings(**{**values, **overrides})


def chunk_map(chunk_id: str, **fields: Any) -> dict[str, Any]:
    """Return a returned chunk map with the given ID."""
    return {"id": chunk_id, "text": f"text of {chunk_id}", "chunk_id": chunk_id, **fields}


def hit(chunk_id: str, score: float) -> dict[str, Any]:
    """Return one search row."""
    return {"chunk": chunk_map(chunk_id, page=1), "score": score}


def test_lucene_query_keeps_only_words_and_lowers_operators() -> None:
    """Special characters vanish and AND/OR/NOT cannot act as operators."""
    found = lucene_query('Who is "Sherlock" AND (Watson)? NOT x*')
    assert found == "Who is Sherlock and Watson not x"
    assert lucene_query("a:b +c -d \\ / ~ ^") == "a b c d"
    assert lucene_query("!!! ???") == ""


def test_candidate_sizes_double_up_to_the_cap() -> None:
    """The first ask is top_k times the oversample; each next doubles; the cap ends it."""
    settings = make_settings()
    assert list(candidate_sizes(3, settings)) == [6, 12, 16]
    assert list(candidate_sizes(20, settings)) == [16]


def test_statements_never_hold_values() -> None:
    """User-supplied values travel as parameters; the statements are fixed constants."""
    for text in (
        chunk_store.VECTOR_SEARCH, chunk_store.KEYWORD_SEARCH, chunk_store.NEIGHBORS,
        chunk_store.BY_IDS, chunk_store.WRITE_CHUNKS, chunk_store.ALL_CHUNKS,
    ):
        assert "$" in text
    assert "$candidates" in chunk_store.VECTOR_SEARCH
    assert "$query" in chunk_store.KEYWORD_SEARCH


def test_ensure_indexes_creates_the_vector_index_once() -> None:
    """The schema statements run, and the vector index is created only when it is missing."""
    driver = FakeDriver([[], [], [], [], [{"found": 0}], []])
    store = ChunkStore(driver, make_settings(embedding_dimension=512))  # type: ignore[arg-type]
    store.ensure_indexes()
    assert driver.calls[-1][0] == chunk_store.CREATE_VECTOR_INDEX
    assert driver.calls[-1][1] == {
        "name": "chunk_embedding", "property": "embedding", "dimension": 512,
    }
    again = FakeDriver([[], [], [], [], [{"found": 1}]])
    ChunkStore(again, make_settings()).ensure_indexes()  # type: ignore[arg-type]
    assert len(again.calls) == 5


def test_ensure_indexes_accepts_a_schema_a_peer_worker_created_first() -> None:
    """Two workers creating the same schema at once: the loser's error is not a failure."""

    class RacingDriver(FakeDriver):
        """Fails the first statement as Neo4j does when a peer created the same schema."""

        def execute_query(self, query: Any, params: dict[str, Any]) -> Any:
            """Raise once for the first statement, then answer as usual."""
            if not self.calls:
                self.calls.append((query.text, params))
                raise ClientError(f"Neo.ClientError.Schema.{chunk_store.SCHEMA_EXISTS}: exists")
            return self._answer(query, params)

    driver = RacingDriver([[], [], [], [{"found": 1}]])
    ChunkStore(driver, make_settings()).ensure_indexes()  # type: ignore[arg-type]
    assert len(driver.calls) == 5
    other = RacingDriver()
    other.execute_query = lambda query, params: (_ for _ in ()).throw(ClientError("syntax"))  # type: ignore[method-assign]
    with pytest.raises(ClientError):
        ChunkStore(other, make_settings()).ensure_indexes()  # type: ignore[arg-type]


def test_write_chunks_batches_and_uses_the_worker_timeout() -> None:
    """Rows go in batches of CHUNK_WRITE_BATCH, and the query carries the timeout."""
    driver = FakeDriver([[{"written": 2}], [{"written": 1}]])
    store = ChunkStore(
        driver, make_settings(chunk_write_batch=2), timeout_s=60.0  # type: ignore[arg-type]
    )
    rows = [chunk_row(f"c{i}", "t", [0.1], {}) for i in range(3)]
    assert store.write_chunks(rows) == 3
    assert [len(params["rows"]) for _, params in driver.calls] == [2, 1]
    assert driver.timeouts == [60.0, 60.0]


@pytest.mark.anyio
async def test_vector_search_stops_when_enough_chunks_pass_the_scope() -> None:
    """Enough in-scope hits on the first ask means one query, with the oversampled count."""
    driver = FakeAsyncDriver([[{"raw": 6, "rows": [hit("a", 0.9), hit("b", 0.8), hit("c", 0.7)]}]])
    store = AsyncChunkStore(driver, make_settings())  # type: ignore[arg-type]
    found = await store.vector_search([0.1, 0.2], "col", ["d1"], 3)
    assert [match.node.node_id for match in found] == ["a", "b", "c"]
    assert len(driver.calls) == 1
    params = driver.calls[0][1]
    assert params["candidates"] == 6 and params["top_k"] == 3
    assert params["embedding"] == [0.1, 0.2] and params["collection_id"] == "col"


@pytest.mark.anyio
async def test_vector_search_asks_for_more_when_the_scope_filters_most_out() -> None:
    """Too few in-scope hits and a full candidate list means a larger second query."""
    driver = FakeAsyncDriver([
        [{"raw": 6, "rows": [hit("a", 0.9)]}],
        [{"raw": 12, "rows": [hit("a", 0.9), hit("b", 0.8), hit("c", 0.7)]}],
    ])
    store = AsyncChunkStore(driver, make_settings())  # type: ignore[arg-type]
    found = await store.vector_search([0.1], "col", ["d1"], 3)
    assert len(found) == 3
    assert [params["candidates"] for _, params in driver.calls] == [6, 12]


@pytest.mark.anyio
async def test_search_stops_at_the_candidate_cap() -> None:
    """A scope that matches nothing stops at CHUNK_SEARCH_MAX_CANDIDATES, not forever."""
    driver = FakeAsyncDriver([[{"raw": n, "rows": []}] for n in (6, 12, 16)])
    store = AsyncChunkStore(driver, make_settings())  # type: ignore[arg-type]
    assert await store.vector_search([0.1], "col", ["d1"], 3) == []
    assert [params["candidates"] for _, params in driver.calls] == [6, 12, 16]


@pytest.mark.anyio
async def test_keyword_search_sends_escaped_words_and_skips_empty_questions() -> None:
    """The Lucene text is words only; a question with no words makes no query."""
    driver = FakeAsyncDriver([[{"raw": 1, "rows": [hit("a", 2.5)]}]])
    store = AsyncChunkStore(driver, make_settings())  # type: ignore[arg-type]
    found = await store.keyword_search('revenue AND "2024"?', "col", ["d1"], 2)
    assert driver.calls[0][1]["query"] == "revenue and 2024"
    assert driver.calls[0][1]["index"] == "chunk_text"
    assert found[0].get_score() == 2.5
    assert await store.keyword_search("???", "col", ["d1"], 2) == []
    assert len(driver.calls) == 1
