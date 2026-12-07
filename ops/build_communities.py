"""Queue a rebuild of one collection's community reports (the broad route's index).

    make communities COLLECTION_ID=<uuid>
(runs this file inside the API container: python - <collection id> < ops/build_communities.py)
The documents need graphs first (make graph). Unchanged graphs mean no model calls.
"""

import sys
from uuid import UUID

from app.workers.tasks import build_collection_communities_task


def main() -> None:
    """Queue the rebuild task for the collection and print its task ID."""
    collection_id = str(UUID(sys.argv[1]))
    result = build_collection_communities_task.delay(collection_id)
    print(f"queued community rebuild {result.id} for collection {collection_id}")


if __name__ == "__main__":
    main()
