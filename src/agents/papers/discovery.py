"""What the discovery and ingestion workers share: the arXiv client and the registry opener.

The work itself is in `agents/workers/services/discovery.py` (search arXiv, drop papers the registry
holds) and `agents/workers/services/ingestion.py` (queue the rest, within the daily cap). The ingest
task (`agents/pending.py`, run by Celery beat) downloads and ingests the queue in the background
(owner, 2026-12-10: ingesting while the user waited took minutes).
"""

from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Protocol, Self
from uuid import UUID

from agents.papers.arxiv.client import ArxivClient
from agents.papers.arxiv.factory import build_arxiv_client
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.registry import PaperRegistry
from agents.papers.schemas import PaperRecord
from app.config.settings import Settings


class Registry(Protocol):
    """The part of the papers registry discovery uses (PaperRegistry, or a fake in tests)."""

    async def __aenter__(self) -> Self:
        """Enter the open connection."""
        ...

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the connection."""
        ...

    async def held(self, collection_id: UUID) -> set[tuple[str, int]]:
        """Return the collection's (arxiv_id, version) pairs in the RAG, queued, or ingesting."""
        ...

    async def held_count(self, collection_id: UUID) -> int:
        """Return how many papers the collection holds: in the RAG, queued, or ingesting."""
        ...

    async def queued_today(self) -> int:
        """Return how many papers questions queued in the last day."""
        ...

    async def reconcile(self, collection_id: UUID, document_ids: list[UUID]) -> int:
        """Mark papers whose RAG document is not in document_ids as deleted; return the count."""
        ...

    async def status_of(
        self, arxiv_id: str, collection_id: UUID, version: int | None
    ) -> list[PaperRecord]:
        """Return the paper's rows for the collection, newest version first."""
        ...

    async def queue(self, papers: list[ArxivPaper], collection_id: UUID) -> list[ArxivPaper]:
        """Queue the papers; return those newly queued."""
        ...


class Discovery:
    """What the loop needs to find and add papers: an arXiv client and a registry opener."""

    def __init__(
        self, arxiv: ArxivClient, open_registry: Callable[[], Awaitable[Registry]]
    ) -> None:
        """Keep the arXiv client and the function that opens a registry connection."""
        self.arxiv = arxiv
        self.open_registry = open_registry

    async def aclose(self) -> None:
        """Close the arXiv client."""
        await self.arxiv.aclose()


def registry_opener(settings: Settings) -> Callable[[], Awaitable[Registry]]:
    """Return the function that opens the papers registry (as role agents_rw)."""

    async def open_registry() -> PaperRegistry:
        """Open the registry connection."""
        return await PaperRegistry.connect(settings)

    return open_registry


def open_discovery(settings: Settings) -> Discovery:
    """Return discovery over the real arXiv and registry (the discovery worker's resources)."""
    return Discovery(build_arxiv_client(settings), registry_opener(settings))


def build_discovery(settings: Settings) -> Discovery | None:
    """Return discovery over the real arXiv and registry, or None when it is turned off."""
    return None if settings.agent_max_discoveries == 0 else open_discovery(settings)
