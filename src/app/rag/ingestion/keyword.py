"""Keyword branch: BM25 over chunk text, written as a native OpenSearch query.

OpenSearch scores a match query with BM25 by default. The query is sent through the native
client, with the same collection and document scope as the vector branch.
"""

from llama_index.core.schema import NodeWithScore, TextNode
from opensearchpy import OpenSearch

from app.config.settings import Settings

# Reference-list chunks carry this metadata value (rag/ingestion/titles.py). Only the graph
# build leaves them out (storage/vectorstore.py load_all_chunks); search reads them.
REFERENCE_SECTION = {"term": {"metadata.section_kind.keyword": "references"}}


def bm25_body(
    query: str, collection_id: str, document_ids: list[str], top_k: int, text_field: str,
) -> dict:
    """Return the BM25 search body. Filters are term and terms queries, never string-built."""
    query_bool: dict = {
        "must": {"match": {text_field: {"query": query}}},
        "filter": [
            {"term": {"metadata.collection_id.keyword": collection_id}},
            {"terms": {"metadata.source_document_id.keyword": document_ids}},
        ],
    }
    return {"size": top_k, "query": {"bool": query_bool}}


def bm25_search(
    client: OpenSearch, query: str, collection_id: str, document_ids: list[str], top_k: int,
    settings: Settings,
) -> list[NodeWithScore]:
    """Run the BM25 query on the chunk index and return the hits as nodes."""
    body = bm25_body(query, collection_id, document_ids, top_k, settings.opensearch_text_field)
    response = client.search(index=settings.opensearch_index_name, body=body)
    return [hit_to_node(hit, settings.opensearch_text_field) for hit in response["hits"]["hits"]]


def hit_to_node(hit: dict, text_field: str) -> NodeWithScore:
    """Convert one OpenSearch hit into a node. The hit ID is the chunk's node ID."""
    source = hit["_source"]
    node = TextNode(
        id_=hit["_id"], text=source.get(text_field, ""), metadata=source.get("metadata", {}),
    )
    return NodeWithScore(node=node, score=float(hit.get("_score") or 0.0))
