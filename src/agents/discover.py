"""Discovery (milestone 4): find papers the collection lacks on arXiv, and ingest them.

The research loop calls this when the grader says what is missing is probably in papers the
collection does not hold. One call: search arXiv by keywords, drop papers the registry already
has, keep at most AGENT_MAX_NEW_PAPERS, ingest them (the ingestion worker waits for each job),
and record every outcome. A failed arXiv search adds no papers and is logged, not raised: the
loop then goes on with the passages it has. A paper that fails to ingest is recorded with its
error and the next one still runs.
"""

from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Protocol, Self
from uuid import UUID

import structlog
from opentelemetry import trace

from agents.discovery.client import ArxivClient
from agents.discovery.factory import build_arxiv_client
from agents.discovery.feed import ArxivError
from agents.ingestion import IngestOutcome, ingest_papers
from agents.registry import PaperRegistry, not_ingested
from agents.retrieval.client import RagClient
from app.config.settings import Settings

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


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

    async def ingested(self) -> set[tuple[str, int]]:
        """Return the (arxiv_id, version) pairs already in the RAG."""
        ...

    async def record(self, outcomes: list[IngestOutcome], collection_id: object) -> None:
        """Save the outcomes."""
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


def build_discovery(settings: Settings) -> Discovery | None:
    """Return discovery over the real arXiv and registry, or None when it is turned off."""
    if settings.agent_max_discoveries == 0:
        return None

    async def open_registry() -> PaperRegistry:
        """Open the registry connection (as role agents_rw)."""
        return await PaperRegistry.connect(settings)

    return Discovery(build_arxiv_client(settings), open_registry)


async def discover_papers(
    rag: RagClient, discovery: Discovery, collection_id: UUID, keywords: str, settings: Settings,
    request_id: str,
) -> list[IngestOutcome]:
    """Search arXiv for the keywords and ingest the new papers; return one outcome per paper."""
    with tracer.start_as_current_span("discover") as span:
        try:
            found = await discovery.arxiv.search_papers(
                keywords, list(settings.arxiv_categories), settings.agent_discovery_candidates
            )
        except ArxivError as exc:
            logger.warning("discovery_search_failed", error=str(exc))
            return []
        async with await discovery.open_registry() as registry:
            papers = not_ingested(found, await registry.ingested())
            papers = papers[: settings.agent_max_new_papers]
            span.set_attribute("discovery.found", len(found))
            span.set_attribute("discovery.new", len(papers))
            logger.info("discovery_searched", found=len(found), new=len(papers))
            outcomes = await ingest_papers(
                rag, discovery.arxiv, collection_id, papers, settings, request_id
            )
            await registry.record(outcomes, collection_id)
    return outcomes
