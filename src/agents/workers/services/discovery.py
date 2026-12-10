"""The discovery worker: find papers the collection lacks on arXiv and hand them to Ingestion.

A small-model call writes the search keywords, arXiv is searched (one request, scoped to
ARXIV_CATEGORIES), papers the registry already holds are dropped, and the rest are passed to the
ingestion worker over A2A with the budget left. A failed arXiv search queues nothing and is
logged, not raised: the loop goes on with the passages it has. arXiv text never reaches a model
prompt, so a hostile abstract cannot steer the loop.
"""

import structlog
from opentelemetry import trace

from agents.llm.client import AgentLlm
from agents.llm.grading import write_arxiv_query
from agents.papers.arxiv.feed import ArxivError
from agents.papers.discovery import Discovery
from agents.papers.registry import not_ingested
from agents.workers.contracts import FIND_PAPERS, QUEUE_PAPERS, FindReport, FindTask, QueueTask
from agents.workers.runtime import BoundSkill, Caller
from app.config.settings import Settings

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class DiscoveryWorker:
    """arXiv search plus the registry's list of papers already held."""

    def __init__(
        self, discovery: Discovery, llm: AgentLlm, settings: Settings, peers: Caller
    ) -> None:
        """Keep the arXiv client and registry opener, the keyword model, and the peer caller."""
        self._discovery = discovery
        self._llm = llm
        self._settings = settings
        self._peers = peers

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [BoundSkill(FIND_PAPERS, self.find)]

    async def find(self, task: FindTask) -> FindReport:
        """Search arXiv for what is missing and have the new papers queued; return their titles."""
        keywords, cost = await write_arxiv_query(
            self._llm, task.question, task.missing, self._settings
        )
        try:
            found = await self._discovery.arxiv.search_papers(
                keywords, list(self._settings.arxiv_categories),
                self._settings.agent_discovery_candidates,
            )
        except ArxivError as exc:
            logger.warning("discovery_search_failed", error=str(exc))
            return FindReport(cost_usd=cost)
        async with await self._discovery.open_registry() as registry:
            new = not_ingested(found, await registry.held())
        new = new[: self._settings.agent_max_new_papers]
        trace.get_current_span().set_attribute("discovery.found", len(found))
        if not new:
            return FindReport(found=len(found), cost_usd=cost)
        queue = QueueTask(
            budget=task.budget.after(1, cost), collection_id=task.collection_id, papers=new
        )
        queued = await self._peers.call(QUEUE_PAPERS, queue)
        logger.info("discovery_searched", found=len(found), queued=len(queued.queued))
        return FindReport(
            found=len(found), queued_titles=[paper.title for paper in queued.queued],
            cost_usd=cost + queued.cost_usd, tool_calls_used=1 + queued.tool_calls_used,
        )
