"""Chunk index on OpenSearch: LlamaIndex's vector store wrapper on the native SDK client."""

from collections.abc import Iterator
from contextlib import closing, contextmanager

from llama_index.vector_stores.opensearch import OpensearchVectorClient, OpensearchVectorStore
from opensearchpy import NotFoundError, OpenSearch

from app.config.settings import Settings
from app.exception_handling.exceptions import IndexingError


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


# Page size when reading every chunk of one document (summaries, graph builds).
ALL_CHUNKS_PAGE = 500


def load_all_chunks(
    client: OpenSearch, document_id: str, settings: Settings
) -> list[tuple[str, str]]:
    """Return every (chunk_id, text) of one document in document order, with no cap.

    Pages with search_after; the chunk ID breaks ties, so the order is stable. [] if no index.
    """
    sort = [*_document_order(), {"metadata.chunk_id.keyword": {"order": "asc"}}]
    body: dict = {
        "size": ALL_CHUNKS_PAGE, "_source": [settings.opensearch_text_field, "metadata.chunk_id"],
        "query": {"term": {"metadata.source_document_id.keyword": document_id}}, "sort": sort,
    }
    chunks: list[tuple[str, str]] = []
    while True:
        try:
            hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
        except NotFoundError:
            return []
        chunks += [_chunk_pair(hit, settings) for hit in hits]
        if len(hits) < ALL_CHUNKS_PAGE:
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
