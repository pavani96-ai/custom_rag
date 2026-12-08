"""Chunk index on OpenSearch: LlamaIndex's vector store wrapper on the native SDK client."""

from collections.abc import Iterator
from contextlib import closing, contextmanager

from llama_index.vector_stores.opensearch import OpensearchVectorClient, OpensearchVectorStore
from opensearchpy import NotFoundError, OpenSearch

from app.config.settings import Settings
from app.exception_handling.exceptions import IndexingError
from app.rag.ingestion.keyword import REFERENCE_SECTION


@contextmanager
def search_client(settings: Settings, timeout_s: int | None = None) -> Iterator[OpenSearch]:
    """Open an OpenSearch client for the block and close it afterwards.

    The timeout defaults to OPENSEARCH_TIMEOUT_S; the worker passes its longer one.
    """
    timeout = settings.opensearch_timeout_s if timeout_s is None else timeout_s
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=timeout)) as client:
        yield client


def build_vector_store(
    client: OpenSearch, dimension: int, settings: Settings
) -> OpensearchVectorStore:
    """Return the chunk vector store on the native client. The index is created on first use."""
    vector_client = OpensearchVectorClient(
        endpoint=settings.opensearch_url, index=settings.opensearch_index_name, dim=dimension,
        embedding_field=settings.opensearch_embedding_field,
        text_field=settings.opensearch_text_field, method=_hnsw_method(settings), os_client=client,
    )
    return OpensearchVectorStore(client=vector_client)


def _hnsw_method(settings: Settings) -> dict:
    """Return the approximate k-NN method settings for the chunk index."""
    return {
        "name": "hnsw",
        "space_type": settings.opensearch_space_type,
        "engine": settings.opensearch_engine,
        "parameters": {
            "ef_construction": settings.opensearch_hnsw_ef_construction,
            "m": settings.opensearch_hnsw_m,
        },
    }


def count_chunks(client: OpenSearch, document_id: str, settings: Settings) -> int | None:
    """Count a document's searchable chunks. Return None if the index is missing."""
    try:
        result = client.count(
            index=settings.opensearch_index_name,
            body={"query": {"term": {"metadata.source_document_id.keyword": document_id}}},
        )
    except NotFoundError:
        return None
    if result["_shards"]["failed"]:
        raise IndexingError("chunk count reported shard failures")
    return result["count"]


def _document_order() -> list[dict]:
    """Sort by page, then by chunk position. Chunks indexed before chunk_index existed sort last."""
    return [
        {"metadata.page": {"order": "asc", "unmapped_type": "long"}},
        {
            "metadata.chunk_index": {
                "order": "asc", "unmapped_type": "long", "missing": "_last",
            }
        },
    ]


def load_all_chunks(
    client: OpenSearch, document_id: str, settings: Settings, skip_references: bool = False,
) -> list[tuple[str, str]]:
    """Return every (chunk_id, text) of one document in document order, with no cap.

    Pages with search_after; the chunk ID breaks ties, so the order is stable. [] if no index.
    With skip_references, reference-list chunks are left out (the graph reads no bibliography).
    """
    sort = [*_document_order(), {"metadata.chunk_id.keyword": {"order": "asc"}}]
    query: dict = {"bool": {"filter": [
        {"term": {"metadata.source_document_id.keyword": document_id}}
    ]}}
    if skip_references:
        query["bool"]["must_not"] = [REFERENCE_SECTION]
    body: dict = {
        "size": settings.opensearch_page_size,
        "_source": [settings.opensearch_text_field, "metadata.chunk_id"],
        "query": query, "sort": sort,
    }
    chunks: list[tuple[str, str]] = []
    while True:
        try:
            hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
        except NotFoundError:
            return []
        chunks += [_chunk_pair(hit, settings) for hit in hits]
        if len(hits) < settings.opensearch_page_size:
            return chunks
        body["search_after"] = hits[-1]["sort"]


def _chunk_pair(hit: dict, settings: Settings) -> tuple[str, str]:
    """Return the chunk ID and text of one hit."""
    source = hit["_source"]
    return source["metadata"]["chunk_id"], source.get(settings.opensearch_text_field, "")


def load_neighbors(
    client: OpenSearch, document_id: str, positions: list[int], settings: Settings
) -> list[dict]:
    """Return the chunks of one document at the given chunk_index positions, as _source dicts.

    [] when there is no index or no position. Chunks indexed before chunk_index existed have no
    position and are never returned.
    """
    if not positions:
        return []
    body = {
        "size": len(positions),
        "query": {
            "bool": {
                "filter": [
                    {"term": {"metadata.source_document_id.keyword": document_id}},
                    {"terms": {"metadata.chunk_index": positions}},
                ]
            }
        },
    }
    try:
        hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
    except NotFoundError:
        return []
    return [hit["_source"] for hit in hits]


def delete_document_chunks(client: OpenSearch, document_id: str, settings: Settings) -> int:
    """Delete every chunk of one document (before it is indexed again) and return the count."""
    try:
        result = client.delete_by_query(
            index=settings.opensearch_index_name,
            body={"query": {"term": {"metadata.source_document_id.keyword": document_id}}},
            refresh=True,
        )
    except NotFoundError:
        return 0
    return int(result.get("deleted", 0))


def delete_chunk_ids(client: OpenSearch, chunk_ids: set[str], settings: Settings) -> int:
    """Delete the chunks with these IDs and return the count. Nothing to delete returns 0."""
    ids = sorted(chunk_ids)
    deleted = 0
    step = settings.opensearch_delete_batch
    for start in range(0, len(ids), step):
        batch = ids[start:start + step]
        try:
            result = client.delete_by_query(
                index=settings.opensearch_index_name,
                body={"query": {"ids": {"values": batch}}}, refresh=True,
            )
        except NotFoundError:
            return deleted
        deleted += int(result.get("deleted", 0))
    return deleted
