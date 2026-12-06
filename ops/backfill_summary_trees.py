"""Queue a summary tree build for every ready document of one collection.

Documents indexed before summary trees existed have none; new uploads get one automatically.
A document whose stored tree already matches its chunks is reused with no model calls.

    make summary-trees COLLECTION_ID=<uuid>
(runs this file inside the API container: python - <collection id> < ops/backfill_summary_trees.py)
"""

import sys
from uuid import UUID

import psycopg

from app.config.settings import get_settings
from app.db.summary_trees import ready_document_ids
from app.workers.tasks import build_summary_tree_task


def main() -> None:
    """Queue one build task per ready document and print how many were queued."""
    collection_id = str(UUID(sys.argv[1]))
    with psycopg.connect(get_settings().database_url) as conn:
        document_ids = ready_document_ids(conn, collection_id)
    for document_id in document_ids:
        build_summary_tree_task.delay(document_id, collection_id)
    print(f"queued summary tree builds for {len(document_ids)} documents")


if __name__ == "__main__":
    main()
