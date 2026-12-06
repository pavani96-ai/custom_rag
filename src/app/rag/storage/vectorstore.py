"""Chunk index on OpenSearch: LlamaIndex's vector store wrapper on the native SDK client."""

from llama_index.vector_stores.opensearch import OpensearchVectorClient, OpensearchVectorStore
from opensearchpy import NotFoundError, OpenSearch

from app.config.settings import Settings
from app.exception_handling.exceptions import IndexingError
from app.observability import get_logger

logger = get_logger(__name__)


def build_vector_store(
    client: OpenSearch, dimension: int, settings: Settings
) -> OpensearchVectorStore:
    """Return the chunk vector store on the native client. The index is created on first use."""
    vector_client = OpensearchVectorClient(
        endpoint=settings.opensearch_url,
        index=settings.opensearch_index_name,
        dim=dimension,
        embedding_field=settings.opensearch_embedding_field,
        text_field=settings.opensearch_text_field,
        method=_hnsw_method(settings),
        os_client=client,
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


def load_chunk_texts(
    client: OpenSearch, document_ids: list[str], settings: Settings
) -> tuple[list[str], int]:
    """Return up to SUMMARY_MAX_CHUNKS chunk texts and the total count. ([], 0) if no index."""
    try:
        result = client.search(
            index=settings.opensearch_index_name,
            body={
                "size": settings.summary_max_chunks,
                "_source": [settings.opensearch_text_field],
                "query": {"terms": {"metadata.source_document_id.keyword": document_ids}},
                "sort": _document_order(),
            },
        )
    except NotFoundError:
        return [], 0
    return _texts_from_hits(result, settings)


def _document_order() -> list[dict]:
    """Sort by page, then by chunk position. Chunks indexed before chunk_index existed sort last."""
    return [
        {"metadata.page": {"order": "asc", "unmapped_type": "long"}},
        {
            "metadata.chunk_index": {
                "order": "asc",
                "unmapped_type": "long",
                "missing": "_last",
            }
        },
    ]


def _texts_from_hits(result: dict, settings: Settings) -> tuple[list[str], int]:
    """Pull the text field out of each hit and log when the index holds more chunks than we load."""
    hits = result["hits"]["hits"]
    total = result["hits"]["total"]["value"]
    if total > len(hits):
        logger.warning("summary_chunks_truncated", total=total, loaded=len(hits))
    field = settings.opensearch_text_field
    texts = [hit["_source"][field] for hit in hits if field in hit.get("_source", {})]
    return texts, total


# Page size when reading every chunk of one document (summary tree build).
ALL_CHUNKS_PAGE = 500


def load_all_chunks(
    client: OpenSearch, document_id: str, settings: Settings
) -> list[tuple[str, str]]:
    """Return every (chunk_id, text) of one document in document order, with no cap.

    Pages with search_after; the chunk ID breaks ties, so the order is stable. [] if no index.
    """
    sort = [*_document_order(), {"metadata.chunk_id.keyword": {"order": "asc"}}]
    body: dict = {
        "size": ALL_CHUNKS_PAGE,
        "_source": [settings.opensearch_text_field, "metadata.chunk_id"],
        "query": {"term": {"metadata.source_document_id.keyword": document_id}},
        "sort": sort,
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
