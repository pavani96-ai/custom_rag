"""Queue a knowledge graph build for ready documents of one collection.

    make graph COLLECTION_ID=<uuid> [DOCUMENT_IDS="<id> <id>"]
(runs this file inside the API container: python - <collection id> [ids] < ops/backfill_graph.py)
With no document IDs, every ready text document is queued; table files never get a graph.
Rebuilding replaces a document's graph.
"""

import asyncio
import sys
from uuid import UUID

from app.config.settings import get_settings
from app.db.collections import ready_documents
from app.db.database import connect_async_db
from app.rag.structured.table_ingest import is_table_file
from app.workers.tasks import build_graph_task


async def main() -> None:
    """Queue one build task per chosen document and print how many were queued."""
    collection_id = str(UUID(sys.argv[1]))
    chosen = [str(UUID(value)) for value in sys.argv[2:]]
    async with connect_async_db(get_settings().database_url) as db:
        documents = await ready_documents(db, UUID(collection_id))
    texts = [d.document_id for d in documents if not is_table_file(d.filename)]
    document_ids = [d for d in chosen if d in texts] if chosen else texts
    for document_id in document_ids:
        build_graph_task.delay(document_id, collection_id)
    print(f"queued graph builds for {len(document_ids)} documents")


if __name__ == "__main__":
    asyncio.run(main())
