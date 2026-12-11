"""Check the papers registry against the collection's real documents (owner, 2026-12-11).

Discovery and the ingest_paper tool both call this before they decide what a collection holds, so
a paper whose RAG document was deleted stops counting as held.
"""

from uuid import UUID

from agents.exceptions import RagError, WorkerError
from agents.workers import contracts
from agents.workers.runtime import Caller
from app.observability.logs import get_logger

logger = get_logger(__name__)


async def reconcile_collection(
    peers: Caller, budget: contracts.Budget, collection_id: UUID
) -> int:
    """Mark registry papers whose RAG document was deleted. Return the tool calls spent.

    If the document list cannot be read the registry is left as it is: a paper deleted in the RAG
    then still counts as held until the next check.
    """
    budget = budget.after(1, 0.0)
    try:
        listed = await peers.call(
            contracts.LIST_PAPERS, contracts.ListTask(budget=budget, collection_id=collection_id)
        )
        ids = [document.document_id for document in listed.documents]
        await peers.call(
            contracts.RECONCILE_PAPERS,
            contracts.ReconcileTask(
                budget=budget.after(1, 0.0), collection_id=collection_id, document_ids=ids
            ),
        )
    except (RagError, WorkerError) as exc:
        logger.warning("reconcile_failed", error=type(exc).__name__)
        return 0
    return 2
