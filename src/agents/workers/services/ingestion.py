"""The ingestion worker: queue papers for background ingestion, and say where a paper stands.

It writes the `agents.papers` queue (as role agents_rw); the Celery beat task `agents.ingest_queue`
(`agents/papers/pending.py`) downloads and indexes what is queued. A paper the registry holds is
not queued twice, and at most AGENT_MAX_NEW_PAPERS go in at once, within AGENT_MAX_QUEUED_PER_DAY.
`ingest_paper` takes an arXiv ID, looks the paper up on arXiv (one request), and queues it through
the same registry path.
"""

from uuid import UUID

from opentelemetry import trace

from agents.llm.prompts import PAPER_OUT_OF_SCOPE
from agents.papers.arxiv.models import split_ref
from agents.papers.discovery import Discovery, Registry
from agents.workers import contracts
from agents.workers.runtime import BoundSkill, Caller
from agents.workers.services.reconcile import reconcile_collection
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)


class IngestionWorker:
    """The writer of the papers queue, and the reader of its status."""

    def __init__(self, discovery: Discovery, settings: Settings, peers: Caller) -> None:
        """Keep the arXiv client and registry opener (shared with Discovery), settings, peers."""
        self._discovery = discovery
        self._settings = settings
        self._peers = peers

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [
            BoundSkill(contracts.QUEUE_PAPERS, self.queue),
            BoundSkill(contracts.INGEST_PAPER, self.ingest_paper),
            BoundSkill(contracts.INGEST_STATUS, self.status),
            BoundSkill(contracts.RECONCILE_PAPERS, self.reconcile),
        ]

    async def queue(self, task: contracts.QueueTask) -> contracts.QueueReport:
        """Queue the papers the registry does not hold, as many as the caps allow."""
        async with await self._discovery.open_registry() as registry:
            allowed, room = await self._room(registry, task.collection_id)
            papers = task.papers[:allowed]
            queued = await registry.queue(papers, task.collection_id) if papers else []
        trace.get_current_span().set_attribute("ingestion.queued", len(queued))
        logger.info("papers_queued", asked=len(task.papers), queued=len(queued), room=room)
        return contracts.QueueReport(queued=queued)

    async def ingest_paper(self, task: contracts.IngestPaperTask) -> contracts.IngestPaperReport:
        """Queue one paper by ID: look it up, check scope and the daily cap, then queue it."""
        arxiv_id, version = split_ref(task.arxiv_id)
        paper = await self._discovery.arxiv.get_paper(arxiv_id, version)
        if paper is None:
            return contracts.IngestPaperReport(outcome="not_found")
        if paper.primary_category not in self._settings.arxiv_categories:
            return contracts.IngestPaperReport(
                outcome="out_of_scope", paper=paper, note=PAPER_OUT_OF_SCOPE
            )
        await reconcile_collection(self._peers, task.budget, task.collection_id)
        async with await self._discovery.open_registry() as registry:
            if (paper.arxiv_id, paper.version) in await registry.held(task.collection_id):
                return contracts.IngestPaperReport(outcome="already_held", paper=paper)
            allowed, _ = await self._room(registry, task.collection_id)
            if allowed < 1:
                return contracts.IngestPaperReport(outcome="cap_reached", paper=paper)
            queued = await registry.queue([paper], task.collection_id)
        outcome = "queued" if queued else "already_held"
        trace.get_current_span().set_attribute("ingestion.queued", len(queued))
        return contracts.IngestPaperReport(outcome=outcome, paper=paper)

    async def status(self, task: contracts.IngestStatusTask) -> contracts.IngestStatusReport:
        """Return the registry's rows for the paper in this collection, newest version first."""
        arxiv_id, version = split_ref(task.arxiv_id)
        async with await self._discovery.open_registry() as registry:
            records = await registry.status_of(arxiv_id, task.collection_id, version)
        return contracts.IngestStatusReport(records=records)

    async def reconcile(self, task: contracts.ReconcileTask) -> contracts.ReconcileReport:
        """Mark papers whose RAG document was deleted, so they stop counting as held."""
        async with await self._discovery.open_registry() as registry:
            deleted = await registry.reconcile(task.collection_id, task.document_ids)
        logger.info("papers_reconciled", deleted=deleted)
        return contracts.ReconcileReport(deleted=deleted)

    async def _room(self, registry: Registry, collection_id: UUID) -> tuple[int, int]:
        """Return how many papers may be queued now, and the room left under the tighter cap.

        Two caps apply: the papers questions may queue per day, and the papers one collection may
        hold (AGENT_MAX_PAPERS_PER_COLLECTION).
        """
        daily = self._settings.agent_max_queued_per_day - await registry.queued_today()
        held = await registry.held_count(collection_id)
        room = min(daily, self._settings.agent_max_papers_per_collection - held)
        return max(0, min(self._settings.agent_max_new_papers, room)), room
