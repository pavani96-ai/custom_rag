"""Chunk store on Neo4j: chunk text, vectors, and the keyword index (owner, 2026-12-09).

One `Chunk` node per chunk, the same node the knowledge graph links entities to. A vector index
(cosine) on `embedding` and a full-text index (Lucene) on `text` serve the two search branches.
Neo4j filters a vector or keyword search after it takes the top candidates, so a scoped search
asks for more candidates than it needs and doubles the request until enough chunks pass the
scope (CHUNK_SEARCH_OVERSAMPLE, CHUNK_SEARCH_MAX_CANDIDATES).

`ChunkStore` (sync) is for the Celery worker: write, count, delete, read. `AsyncChunkStore` is
for the API: search, neighbors, read, count. The Cypher text is shared; every value is a query
parameter. Only constants of this module are formatted into statement text.
"""

import re
from collections.abc import Iterator, Sequence
from typing import Any

from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.graph_stores.neo4j.neo4j_property_graph import BASE_ENTITY_LABEL
from neo4j import AsyncDriver, AsyncGraphDatabase, Driver, GraphDatabase, Query
from neo4j.exceptions import ClientError

from app.config.settings import Settings

VECTOR_INDEX = "chunk_embedding"
DEFAULT_PROPERTY = "embedding"
# Neo4j raises this even for IF NOT EXISTS when two workers create the same schema at once.
SCHEMA_EXISTS = "EquivalentSchemaRuleAlreadyExists"
FULLTEXT_INDEX = "chunk_text"
# Chunk and entity nodes share the __Node__ label and its unique id (LlamaIndex's graph store).
NODE_LABEL = "__Node__"
CHUNK_LABEL = "Chunk"
# Chunk properties that are not text or vector: what a search hit carries back as metadata.
METADATA_FIELDS = (
    "chunk_id", "workspace_id", "collection_id", "source_document_id", "filename", "page",
    "headings", "chunk_index", "document_title", "section_kind", "injection_risk",
    "injection_reason",
)
_RETURNED = ("id", "text", *METADATA_FIELDS)


def chunk_map(node: str) -> str:
    """Return a Cypher map of one chunk's fields, read from the node expression (a constant)."""
    return "{" + ", ".join(f"{name}: {node}.{name}" for name in _RETURNED) + "}"


def scope(node: str) -> str:
    """Return the Cypher condition that keeps a node inside the question's collection/documents."""
    return f"{node}.collection_id = $collection_id AND {node}.source_document_id IN $document_ids"


CHUNK_MAP = chunk_map("n")

SCHEMA_STATEMENTS = (
    f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{NODE_LABEL}`) REQUIRE n.id IS UNIQUE",
    f"CREATE INDEX chunk_document IF NOT EXISTS FOR (n:{CHUNK_LABEL}) ON (n.source_document_id)",
    f"CREATE INDEX chunk_collection IF NOT EXISTS FOR (n:{CHUNK_LABEL}) ON (n.collection_id)",
    f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS "
    f"FOR (n:{CHUNK_LABEL}) ON EACH [n.text]",
)
HAS_VECTOR_INDEX = "SHOW INDEXES YIELD name WHERE name = $name RETURN count(*) AS found"
CREATE_VECTOR_INDEX = (
    f"CALL db.index.vector.createNodeIndex($name, '{CHUNK_LABEL}', $property, $dimension, "
    "'cosine')"
)
WRITE_CHUNKS = f"""
UNWIND $rows AS row
MERGE (n:`{NODE_LABEL}` {{id: row.id}})
SET n:{CHUNK_LABEL}, n.text = row.text
SET n += row.metadata
WITH n, row
CALL db.create.setNodeVectorProperty(n, $property, row.embedding)
RETURN count(*) AS written
"""
# Embedding-profile migration: the chunks of a collection that have no vector under a property yet,
# and the write that gives them one. The property name comes from app.rag.providers.profiles.
COUNT_COLLECTION = f"MATCH (n:{CHUNK_LABEL} {{collection_id: $collection_id}}) RETURN count(n) AS n"
CHUNKS_WITHOUT = f"""
MATCH (n:{CHUNK_LABEL} {{collection_id: $collection_id}})
WHERE n[$property] IS NULL
RETURN n.id AS id, n.text AS text LIMIT $limit
"""
SET_VECTORS = f"""
UNWIND $rows AS row
MATCH (n:{CHUNK_LABEL} {{id: row.id}})
CALL db.create.setNodeVectorProperty(n, $property, row.embedding)
RETURN count(*) AS written
"""
COUNT_CHUNKS = f"MATCH (n:{CHUNK_LABEL} {{source_document_id: $document_id}}) RETURN count(n) AS n"
DELETE_DOCUMENT = f"""
MATCH (n:{CHUNK_LABEL} {{source_document_id: $document_id}})
DETACH DELETE n
RETURN count(*) AS deleted
"""
DELETE_COLLECTION = f"""
MATCH (n:{CHUNK_LABEL} {{collection_id: $collection_id}})
DETACH DELETE n
RETURN count(*) AS deleted
"""
DELETE_GRAPH_DOCUMENT = """
MATCH (d:GraphDocument {id: $document_id}) DETACH DELETE d
"""
DELETE_ORPHAN_ENTITIES = f"""
MATCH (e:`{BASE_ENTITY_LABEL}`) WHERE NOT (e)<-[:MENTIONS]-(:{CHUNK_LABEL}) DETACH DELETE e
"""
DELETE_IDS = f"""
MATCH (n:{CHUNK_LABEL}) WHERE n.id IN $ids
DETACH DELETE n
RETURN count(*) AS deleted
"""
ALL_CHUNKS = f"""
MATCH (n:{CHUNK_LABEL} {{source_document_id: $document_id}})
WHERE NOT ($skip_references AND n.section_kind = 'references')
RETURN n.id AS id, n.text AS text
ORDER BY n.page, n.chunk_index, n.id
"""
NEIGHBORS = f"""
MATCH (n:{CHUNK_LABEL} {{source_document_id: $document_id}})
WHERE n.chunk_index IN $positions
RETURN {CHUNK_MAP} AS chunk
"""
BY_IDS = f"""
MATCH (n:{CHUNK_LABEL}) WHERE n.id IN $ids AND {scope('n')}
RETURN {CHUNK_MAP} AS chunk
"""
# The unfiltered candidate count (raw) tells the caller whether the index has more to give.
VECTOR_SEARCH = f"""
CALL db.index.vector.queryNodes($index, $candidates, $embedding) YIELD node AS n, score
WITH collect({{n: n, score: score}}) AS hits
RETURN size(hits) AS raw, [h IN hits WHERE {scope("h.n")} |
    {{chunk: {chunk_map("h.n")}, score: h.score}}][..$top_k] AS rows
"""
KEYWORD_SEARCH = f"""
CALL db.index.fulltext.queryNodes($index, $query, {{limit: $candidates}}) YIELD node AS n, score
WITH collect({{n: n, score: score}}) AS hits
RETURN size(hits) AS raw, [h IN hits WHERE {scope("h.n")} |
    {{chunk: {chunk_map("h.n")}, score: h.score}}][..$top_k] AS rows
"""
_WORD = re.compile(r"\w+")
_OPERATORS = {"AND", "OR", "NOT"}


def lucene_query(text: str) -> str:
    """Return the question's words as a Lucene query with no operators or special characters.

    User text never reaches Lucene as syntax: only word characters are kept, and the words that
    Lucene reads as operators are lower-cased. Words are joined with spaces, so any of them may
    match (the same as a plain match query).
    """
    words = _WORD.findall(text)
    return " ".join(word.lower() if word in _OPERATORS else word for word in words)


def candidate_sizes(top_k: int, settings: Settings) -> Iterator[int]:
    """Yield how many candidates to ask for: the first guess, then doubled up to the cap."""
    cap = settings.chunk_search_max_candidates
    size = min(top_k * settings.chunk_search_oversample, cap)
    while True:
        yield size
        if size >= cap:
            return
        size = min(size * 2, cap)


def chunk_row(chunk_id: str, text: str, embedding: Sequence[float], metadata: dict) -> dict:
    """Return one chunk as the write statement takes it. Empty metadata values are dropped."""
    kept = {key: value for key, value in metadata.items() if value is not None}
    return {"id": chunk_id, "text": text, "embedding": list(embedding), "metadata": kept}


def node_from_map(chunk: dict[str, Any], score: float = 0.0) -> NodeWithScore:
    """Build a node from one returned chunk map; the node ID is the chunk's ID."""
    metadata = {key: chunk[key] for key in METADATA_FIELDS if chunk.get(key) is not None}
    node = TextNode(id_=chunk["id"], text=chunk.get("text") or "", metadata=metadata)
    return NodeWithScore(node=node, score=score)


def _batches(rows: list[Any], size: int) -> Iterator[list[Any]]:
    """Yield the rows in lists of at most `size`."""
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def _query(text: str, timeout_s: float) -> Query:
    """Wrap a statement with the query timeout (a Neo4j-side limit, from settings)."""
    return Query(text, timeout=timeout_s)


def _auth(settings: Settings) -> tuple[str, str]:
    """Return the Neo4j user and password."""
    return settings.neo4j_user, settings.neo4j_password.get_secret_value()


class ChunkStore:
    """Sync chunk store for the worker, over one pooled driver. Reads and writes use autocommit
    transactions through sessions, one statement each, so a retry can repeat them safely."""

    def __init__(self, driver: Driver, settings: Settings, timeout_s: float | None = None) -> None:
        """Keep the driver and the per-query timeout (the worker passes its longer one)."""
        self.driver = driver
        self.settings = settings
        self.timeout_s = settings.neo4j_timeout_s if timeout_s is None else timeout_s

    @classmethod
    def connect(cls, settings: Settings, timeout_s: float | None = None) -> "ChunkStore":
        """Open a driver on the configured server."""
        driver = GraphDatabase.driver(settings.neo4j_uri, auth=_auth(settings))
        return cls(driver, settings, timeout_s)

    def close(self) -> None:
        """Close the driver and its connections."""
        self.driver.close()

    def run(self, text: str, **params: Any) -> list[dict[str, Any]]:
        """Run one statement and return its rows as dicts."""
        records, _, _ = self.driver.execute_query(_query(text, self.timeout_s), params)
        return [record.data() for record in records]

    def ensure_vector_index(self, name: str, prop: str, dimension: int) -> None:
        """Create a vector index on a chunk property if missing (a migration target's)."""
        if not self.run(HAS_VECTOR_INDEX, name=name)[0]["found"]:
            self._create(CREATE_VECTOR_INDEX, name=name, property=prop, dimension=dimension)

    def count_collection(self, collection_id: str) -> int:
        """Return how many chunks the collection has."""
        return self.run(COUNT_COLLECTION, collection_id=collection_id)[0]["n"]

    def chunks_without(self, collection_id: str, prop: str, limit: int) -> list[tuple[str, str]]:
        """Return up to `limit` (chunk_id, text) of the collection chunks with no `prop` vector."""
        rows = self.run(CHUNKS_WITHOUT, collection_id=collection_id, property=prop, limit=limit)
        return [(row["id"], row["text"] or "") for row in rows]

    def set_vectors(self, prop: str, rows: list[dict]) -> int:
        """Write a vector under `prop` on each chunk in rows ({"id", "embedding"}). Return count."""
        return self.run(SET_VECTORS, rows=rows, property=prop)[0]["written"]

    def ensure_indexes(self) -> None:
        """Create the constraint, property indexes, full-text index, and vector index if missing.

        The vector index takes EMBEDDING_DIMENSION; a different dimension needs a new index
        name (VECTOR_INDEX) and a reindex.
        """
        for statement in SCHEMA_STATEMENTS:
            self._create(statement)
        found = self.run(HAS_VECTOR_INDEX, name=VECTOR_INDEX)[0]["found"]
        if not found:
            dimension = self.settings.embedding_dimension
            self._create(
                CREATE_VECTOR_INDEX, name=VECTOR_INDEX, property=DEFAULT_PROPERTY,
                dimension=dimension,
            )

    def _create(self, statement: str, **params: Any) -> None:
        """Run a schema statement; a peer worker that created the same schema first is fine."""
        try:
            self.run(statement, **params)
        except ClientError as error:
            if SCHEMA_EXISTS not in str(error):
                raise

    def write_chunks(self, rows: list[dict], prop: str = DEFAULT_PROPERTY) -> int:
        """Write chunk rows (see chunk_row) in batches. An existing chunk is updated in place.

        The vector goes under `prop`: the collection's embedding profile property.
        """
        written = 0
        for batch in _batches(rows, self.settings.chunk_write_batch):
            written += self.run(WRITE_CHUNKS, rows=batch, property=prop)[0]["written"]
        return written

    def count(self, document_id: str) -> int:
        """Return how many chunks the document has."""
        return self.run(COUNT_CHUNKS, document_id=document_id)[0]["n"]

    def delete_document(self, document_id: str) -> int:
        """Delete every chunk of the document (its graph links go with them). Return the count."""
        return self.run(DELETE_DOCUMENT, document_id=document_id)[0]["deleted"]

    def delete_ids(self, chunk_ids: set[str]) -> int:
        """Delete the chunks with these IDs. Nothing to delete returns 0."""
        ids = sorted(chunk_ids)
        deleted = 0
        for batch in _batches(ids, self.settings.chunk_write_batch):
            deleted += self.run(DELETE_IDS, ids=batch)[0]["deleted"]
        return deleted

    def all_chunks(self, document_id: str, skip_references: bool = False) -> list[tuple[str, str]]:
        """Return every (chunk_id, text) of one document in document order, with no cap.

        With skip_references, reference-list chunks are left out (the graph reads no bibliography).
        """
        rows = self.run(ALL_CHUNKS, document_id=document_id, skip_references=skip_references)
        return [(row["id"], row["text"] or "") for row in rows]


class AsyncChunkStore:
    """Async chunk store for the API request path, over one pooled async driver."""

    def __init__(
        self, driver: AsyncDriver, settings: Settings, timeout_s: float | None = None
    ) -> None:
        """Keep the driver and the per-query timeout."""
        self.driver = driver
        self.settings = settings
        self.timeout_s = settings.neo4j_timeout_s if timeout_s is None else timeout_s

    @classmethod
    def connect(cls, settings: Settings, timeout_s: float | None = None) -> "AsyncChunkStore":
        """Open an async driver on the configured server (call it inside the running loop)."""
        driver = AsyncGraphDatabase.driver(settings.neo4j_uri, auth=_auth(settings))
        return cls(driver, settings, timeout_s)

    async def close(self) -> None:
        """Close the driver and its connections."""
        await self.driver.close()

    async def run(self, text: str, **params: Any) -> list[dict[str, Any]]:
        """Run one statement and return its rows as dicts."""
        records, _, _ = await self.driver.execute_query(_query(text, self.timeout_s), params)
        return [record.data() for record in records]

    async def count(self, document_id: str) -> int:
        """Return how many chunks the document has."""
        return (await self.run(COUNT_CHUNKS, document_id=document_id))[0]["n"]

    async def delete_document(self, document_id: str) -> int:
        """Delete the document's chunks, its graph marker, and entities no chunk mentions now.

        Return the number of chunks deleted. Safe to repeat: a second run deletes nothing.
        """
        deleted = (await self.run(DELETE_DOCUMENT, document_id=document_id))[0]["deleted"]
        await self.run(DELETE_GRAPH_DOCUMENT, document_id=document_id)
        await self.run(DELETE_ORPHAN_ENTITIES)
        return deleted

    async def delete_collection(self, collection_id: str) -> int:
        """Delete every chunk still tagged with the collection, then entities nothing mentions.

        Catches chunks whose document row is gone. Return the number deleted; safe to repeat.
        """
        deleted = (await self.run(DELETE_COLLECTION, collection_id=collection_id))[0]["deleted"]
        await self.run(DELETE_ORPHAN_ENTITIES)
        return deleted

    async def all_chunks(
        self, document_id: str, skip_references: bool = False
    ) -> list[tuple[str, str]]:
        """Return every (chunk_id, text) of one document in document order, with no cap."""
        rows = await self.run(
            ALL_CHUNKS, document_id=document_id, skip_references=skip_references
        )
        return [(row["id"], row["text"] or "") for row in rows]

    async def neighbors(self, document_id: str, positions: list[int]) -> list[dict]:
        """Return the chunks of one document at these chunk_index positions, as chunk maps.

        [] when there is no position. Chunks written without a position are never returned.
        """
        if not positions:
            return []
        return [
            row["chunk"]
            for row in await self.run(NEIGHBORS, document_id=document_id, positions=positions)
        ]

    async def by_ids(
        self, chunk_ids: list[str], collection_id: str, document_ids: list[str]
    ) -> dict[str, dict]:
        """Return the chunks with these IDs that are inside the scope, keyed by ID."""
        if not chunk_ids:
            return {}
        rows = await self.run(
            BY_IDS, ids=chunk_ids, collection_id=collection_id, document_ids=document_ids
        )
        return {row["chunk"]["id"]: row["chunk"] for row in rows}

    async def vector_search(
        self, embedding: Sequence[float], collection_id: str, document_ids: list[str],
        top_k: int, index: str = VECTOR_INDEX,
    ) -> list[NodeWithScore]:
        """Return the top_k chunks nearest to the embedding inside the scope, best first.

        `index` is the collection's profile index (the default one unless it was migrated).
        """
        params = {
            "index": index, "embedding": list(embedding), "collection_id": collection_id,
            "document_ids": document_ids, "top_k": top_k,
        }
        return await self._scoped(VECTOR_SEARCH, params, top_k)

    async def keyword_search(
        self, query: str, collection_id: str, document_ids: list[str], top_k: int
    ) -> list[NodeWithScore]:
        """Return the top_k chunks that best match the question's words inside the scope."""
        words = lucene_query(query)
        if not words:
            return []
        params = {
            "index": FULLTEXT_INDEX, "query": words, "collection_id": collection_id,
            "document_ids": document_ids, "top_k": top_k,
        }
        return await self._scoped(KEYWORD_SEARCH, params, top_k)

    async def _scoped(self, text: str, params: dict[str, Any], top_k: int) -> list[NodeWithScore]:
        """Run a search with a growing candidate count until top_k chunks pass the scope.

        Stops when enough chunks pass, when the index gave fewer candidates than were asked for
        (it has no more), or at CHUNK_SEARCH_MAX_CANDIDATES.
        """
        rows: list[dict] = []
        for candidates in candidate_sizes(top_k, self.settings):
            result = (await self.run(text, candidates=candidates, **params))[0]
            rows = result["rows"]
            if len(rows) >= top_k or result["raw"] < candidates:
                break
        return [node_from_map(row["chunk"], float(row["score"])) for row in rows]


_async_stores: dict[tuple[str, str], AsyncChunkStore] = {}


def get_async_chunk_store(settings: Settings) -> AsyncChunkStore:
    """Return this process's async store for the configured server; its pool is reused.

    Call it inside the running event loop. The app closes the stores when it stops.
    """
    key = (settings.neo4j_uri, settings.neo4j_user)
    if key not in _async_stores:
        _async_stores[key] = AsyncChunkStore.connect(settings)
    return _async_stores[key]


async def close_async_chunk_stores() -> None:
    """Close every async store this process opened."""
    stores = list(_async_stores.values())
    _async_stores.clear()
    for store in stores:
        await store.close()
