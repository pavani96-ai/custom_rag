"""The retrieval worker: the RAG's search, answer, and document list as skills.

It wraps the agents' own RAG client (typed, with retries, tracing headers, and the caller's
token), not `app/mcp`: that server is a synchronous client of the API for people's tools and
carries no user token. It builds no retrieval of its own.
"""

from uuid import uuid4

from agents.retrieval.client import RagClient
from agents.workers.contracts import (
    ASK,
    LIST_PAPERS,
    SEARCH,
    AskReport,
    AskTask,
    ListReport,
    ListTask,
    SearchReport,
    SearchTask,
)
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
            BoundSkill(SEARCH, self.search), BoundSkill(ASK, self.ask),
            BoundSkill(LIST_PAPERS, self.list_papers),
        ]

    async def search(self, task: SearchTask) -> SearchReport:
        """Return the ranked passages for the query."""
        passages = await self._rag.search(
            task.collection_id, task.query, task.top_k, request_id()
        )
        return SearchReport(passages=passages)

    async def ask(self, task: AskTask) -> AskReport:
        """Return the RAG's routed, cited answer."""
        answer = await self._rag.ask(task.collection_id, task.question, request_id())
        return AskReport(answer=answer)

    async def list_papers(self, task: ListTask) -> ListReport:
        """Return the collection's documents."""
        documents = await self._rag.list_documents(task.collection_id, request_id())
        return ListReport(documents=documents)


def request_id() -> str:
    """Return the trace ID that came with the call, so the RAG logs the question's own trace."""
    return current_trace_id() or uuid4().hex
