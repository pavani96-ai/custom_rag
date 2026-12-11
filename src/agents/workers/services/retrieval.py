"""The retrieval worker: the RAG's search, answer, and document list as skills.

It wraps the agents' own RAG client (typed, with retries, tracing headers, and the caller's
token), not `app/mcp`: that server is a synchronous client of the API for people's tools and
carries no user token. It builds no retrieval of its own.
"""

from uuid import uuid4

from agents.retrieval.client import RagClient
from agents.workers import contracts
from agents.workers.runtime import BoundSkill
from app.observability.tracing import current_trace_id


class RetrievalWorker:
    """Reads the collection through the RAG's HTTP API."""

    def __init__(self, rag: RagClient) -> None:
        """Keep the RAG client."""
        self._rag = rag

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [
            BoundSkill(contracts.SEARCH, self.search), BoundSkill(contracts.ASK, self.ask),
            BoundSkill(contracts.LIST_PAPERS, self.list_papers),
            BoundSkill(contracts.WHO_AM_I, self.who_am_i),
            BoundSkill(contracts.GET_COLLECTION, self.get_collection),
        ]

    async def search(self, task: contracts.SearchTask) -> contracts.SearchReport:
        """Return the ranked passages for the query."""
        passages = await self._rag.search(
            task.collection_id, task.query, task.top_k, request_id(), task.multihop
        )
        return contracts.SearchReport(passages=passages)

    async def ask(self, task: contracts.AskTask) -> contracts.AskReport:
        """Return the RAG's routed, cited answer."""
        answer = await self._rag.ask(task.collection_id, task.question, request_id())
        return contracts.AskReport(answer=answer)

    async def list_papers(self, task: contracts.ListTask) -> contracts.ListReport:
        """Return the collection's documents."""
        documents = await self._rag.list_documents(task.collection_id, request_id())
        return contracts.ListReport(documents=documents)

    async def get_collection(self, task: contracts.CollectionTask) -> contracts.CollectionReport:
        """Return whether the collection is a research collection (the RAG checks access)."""
        collection = await self._rag.collection(task.collection_id, request_id())
        return contracts.CollectionReport(research=collection.research)

    async def who_am_i(self, task: contracts.WhoTask) -> contracts.WhoReport:
        """Return the caller's verified user ID."""
        return contracts.WhoReport(user_id=await self._rag.me(request_id()))


def request_id() -> str:
    """Return the trace ID that came with the call, so the RAG logs the question's own trace."""
    return current_trace_id() or uuid4().hex
