"""Scan the chunks already indexed for one collection and mark risky ones, with no re-embedding.

Chunks indexed before the ingest scan existed have no `injection_risk` metadata. This reads each
ready document's chunks, runs the same scan as ingest (pattern match, then the NeMo document
rail), and sets `injection_risk` and `injection_reason` on the flagged ones in place.

    make injection-scan COLLECTION_ID=<uuid>
(runs this file inside the API container: python - <collection id> < ops/backfill_injection_scan.py)
"""

import sys
from contextlib import closing
from uuid import UUID

import psycopg
from opensearchpy import OpenSearch

from app.config.settings import get_settings
from app.db.summary_trees import ready_document_ids
from app.guardrails.scan import REASON_KEY, RISK_KEY, scan_chunks
from app.rag.storage.vectorstore import load_all_chunks


def main() -> None:
    """Scan every ready document of the collection and print how many chunks were flagged."""
    collection_id = str(UUID(sys.argv[1]))
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        document_ids = ready_document_ids(conn, collection_id)
    flagged = 0
    with closing(OpenSearch(hosts=[settings.opensearch_url], timeout=60)) as client:
        for document_id in document_ids:
            flagged += _scan_document(client, settings, document_id)
        client.indices.refresh(index=settings.opensearch_index_name)
    print(f"scanned {len(document_ids)} documents, flagged {flagged} chunks")


def _scan_document(client: OpenSearch, settings, document_id: str) -> int:  # type: ignore[no-untyped-def]
    """Scan one document's chunks, mark the flagged ones, and return how many were flagged."""
    chunks = load_all_chunks(client, document_id, settings)
    reasons = scan_chunks(settings, [text for _, text in chunks])
    flagged = 0
    for (chunk_id, _), reason in zip(chunks, reasons, strict=True):
        if reason:
            _mark_chunk(client, settings.opensearch_index_name, chunk_id, reason)
            flagged += 1
    print(f"{document_id}: {len(chunks)} chunks, {flagged} flagged")
    return flagged


def _mark_chunk(client: OpenSearch, index: str, chunk_id: str, reason: str) -> None:
    """Set the risk metadata on one indexed chunk (its OpenSearch ID is the chunk ID)."""
    body = {"doc": {"metadata": {RISK_KEY: True, REASON_KEY: reason}}}
    client.update(index=index, id=chunk_id, body=body)


if __name__ == "__main__":
    main()
