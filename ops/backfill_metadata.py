"""Add document titles and section kinds to one collection's indexed chunks, with no re-embedding.

Chunks indexed before 2026-12-08 have no `document_title` or `section_kind` metadata. For each
ready document this reads the title the same way ingest does (LlamaIndex TitleExtractor on the
first chunks, stored on the document so it is read once; a table file's title is its file name),
then sets both fields on every chunk in place with parameterized update-by-query scripts.

    make metadata-backfill COLLECTION_ID=<uuid>
(runs this file inside the API container: python - <collection id> < ops/backfill_metadata.py)
"""

import sys
from uuid import UUID

from opensearchpy import OpenSearch

from app.config.settings import Settings, get_settings
from app.db.collections import ready_documents
from app.db.database import Db, connect_db
from app.rag.ingestion.titles import (
    BODY,
    REFERENCES,
    document_title,
    section_kind,
    title_text,
)
from app.rag.storage.vectorstore import search_client
from app.rag.structured.table_ingest import is_table_file
from app.schema.models import DocumentSummary

SET_FIELDS = (
    "ctx._source.metadata.document_title = params.title; "
    "ctx._source.metadata.section_kind = params.kind"
)
PAGE = 500


def main() -> None:
    """Backfill every ready document of the collection and print each title and counts."""
    collection_id = UUID(sys.argv[1])
    settings = get_settings()
    with connect_db(settings.database_url) as db:
        documents = ready_documents(db, collection_id)
        with search_client(settings, settings.opensearch_worker_timeout_s) as client:
            for document in documents:
                _backfill(db, client, settings, document)
            client.indices.refresh(index=settings.opensearch_index_name)


def _backfill(db: Db, client: OpenSearch, settings: Settings, document: DocumentSummary) -> None:
    """Read the document's title, then set the title and section kind on its chunks."""
    title = _title(db, client, settings, document)
    references = _reference_chunk_ids(client, settings, document.document_id)
    _set(client, settings, document.document_id, title, BODY, exclude=references)
    if references:
        _set(client, settings, document.document_id, title, REFERENCES, only=references)
    print(f"{document.filename}: title={title!r}, reference chunks={len(references)}")


def _title(db: Db, client: OpenSearch, settings: Settings, document: DocumentSummary) -> str:
    """Return the title as ingest writes it: the file name for a table file."""
    if is_table_file(document.filename):
        return document.filename
    texts = _first_chunks(client, settings, document.document_id)
    return document_title(db, document.document_id, texts, settings)


def _first_chunks(client: OpenSearch, settings: Settings, document_id: str) -> list[str]:
    """Return the document's first chunks in order, each headed by its headings (as at ingest)."""
    body = {
        "size": settings.title_extract_nodes,
        "_source": [settings.opensearch_text_field, "metadata.headings"],
        "query": {"term": {"metadata.source_document_id.keyword": document_id}},
        "sort": [{"metadata.page": "asc"}, {"metadata.chunk_index": "asc"}],
    }
    hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
    return [
        title_text(hit["_source"].get(settings.opensearch_text_field, ""),
                   hit["_source"]["metadata"].get("headings") or "")
        for hit in hits
    ]


def _reference_chunk_ids(client: OpenSearch, settings: Settings, document_id: str) -> list[str]:
    """Return the IDs of the document's chunks whose headings mark a reference list."""
    body: dict = {
        "size": PAGE, "_source": ["metadata.chunk_id", "metadata.headings"],
        "query": {"term": {"metadata.source_document_id.keyword": document_id}},
        "sort": [{"metadata.chunk_id.keyword": {"order": "asc"}}],
    }
    found: list[str] = []
    while True:
        hits = client.search(index=settings.opensearch_index_name, body=body)["hits"]["hits"]
        for hit in hits:
            metadata = hit["_source"]["metadata"]
            if section_kind(metadata.get("headings") or "") == REFERENCES:
                found.append(metadata["chunk_id"])
        if len(hits) < PAGE:
            return found
        body["search_after"] = hits[-1]["sort"]


def _set(
    client: OpenSearch, settings: Settings, document_id: str, title: str, kind: str,
    only: list[str] | None = None, exclude: list[str] | None = None,
) -> None:
    """Set document_title and section_kind on the document's chunks (all, only, or all but)."""
    query: dict = {"bool": {"filter": [
        {"term": {"metadata.source_document_id.keyword": document_id}}
    ]}}
    if only:
        query["bool"]["filter"].append({"terms": {"metadata.chunk_id.keyword": only}})
    if exclude:
        query["bool"]["must_not"] = [{"terms": {"metadata.chunk_id.keyword": exclude}}]
    body = {
        "query": query,
        "script": {"source": SET_FIELDS, "lang": "painless",
                   "params": {"title": title, "kind": kind}},
    }
    client.update_by_query(
        index=settings.opensearch_index_name, body=body, conflicts="proceed", refresh=True
    )


if __name__ == "__main__":
    main()
