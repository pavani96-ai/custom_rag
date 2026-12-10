"""The ingestion worker: queue papers for background ingestion, within the daily cap.

It writes the `agents.papers` queue (as role agents_rw); the Celery beat task `agents.ingest_queue`
(`agents/pending.py`) downloads and indexes what is queued. A paper the registry holds is not
queued twice, and at most AGENT_MAX_NEW_PAPERS go in at once, within AGENT_MAX_QUEUED_PER_DAY.
"""

from collections.abc import Awaitable, Callable

import structlog
from opentelemetry import trace

from agents.papers.discovery import Registry
from agents.workers.contracts import QUEUE_PAPERS, QueueReport, QueueTask
from agents.workers.runtime import BoundSkill
from app.config.settings import Settings

logger = structlog.get_logger(__name__)


class IngestionWorker:
    """The writer of the papers queue."""

    def __init__(
        self, open_registry: Callable[[], Awaitable[Registry]], settings: Settings
    ) -> None:
        """Keep the function that opens the registry and the settings."""
        self._open_registry = open_registry
        self._settings = settings

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [BoundSkill(QUEUE_PAPERS, self.queue)]

    async def queue(self, task: QueueTask) -> QueueReport:
        """Queue the papers the registry does not hold, as many as the caps allow."""
        async with await self._open_registry() as registry:
            room = self._settings.agent_max_queued_per_day - await registry.queued_today()
            allowed = max(0, min(self._settings.agent_max_new_papers, room))
            papers = task.papers[:allowed]
            queued = await registry.queue(papers, task.collection_id) if papers else []
        trace.get_current_span().set_attribute("ingestion.queued", len(queued))
        logger.info("papers_queued", asked=len(task.papers), queued=len(queued), room=room)
        return QueueReport(queued=queued)
