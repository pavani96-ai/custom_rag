"""Queue a knowledge graph build for ready documents of one collection.

    make graph COLLECTION_ID=<uuid> [DOCUMENT_IDS="<id> <id>"]
(runs this file inside the API container: python - <collection id> [ids] < ops/backfill_graph.py)
With no document IDs, every ready document is queued. Rebuilding replaces a document's graph.
"""

import sys
from uuid import UUID

import psycopg

from app.config.settings import get_settings
from app.db.summary_trees import ready_document_ids
from app.workers.tasks import build_graph_task


def main() -> None:
    """Queue one build task per chosen document and print how many were queued."""
    collection_id = str(UUID(sys.argv[1]))
    chosen = [str(UUID(value)) for value in sys.argv[2:]]
    with psycopg.connect(get_settings().database_url) as conn:
        document_ids = chosen or ready_document_ids(conn, collection_id)
    for document_id in document_ids:
        build_graph_task.delay(document_id, collection_id)
    print(f"queued graph builds for {len(document_ids)} documents")


if __name__ == "__main__":
    main()
