"""The registry of ingested arXiv papers (milestone 2): `agents.papers` in PostgreSQL.

One row per (arxiv_id, version, collection): a paper is held for one collection, not for all of
them (owner, 2026-12-11; migration 0017). The ingestion worker records each outcome here, so a
paper is never ingested twice into a collection and a failed PDF shows with its error. The same
table is the queue for papers a question asked for (2026-12-10): `queue` adds them as `queued`,
the ingest task `claim`s them and records the outcome. The agents use their own schema and
role (owner, 2026-12-09, an exception to "all SQL through Db"): the connection switches to
`agents_rw`, which can reach nothing but `agents.papers` (migration 0014). Every statement is
parameterized.
"""

from types import TracebackType
from typing import Self
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from agents.llm import prompts
from agents.papers.arxiv.models import ArxivPaper
from agents.papers.schemas import IngestOutcome, PaperRecord
from app.config.settings import Settings


class PaperRegistry:
    """An open connection to the registry; use it as `async with PaperRegistry.open(...)`."""

    def __init__(self, conn: psycopg.AsyncConnection) -> None:
        """Wrap a connection that already runs as agents_rw."""
        self._conn = conn

    @classmethod
    async def connect(cls, settings: Settings) -> Self:
        """Open the connection with the database's login, then switch to the agents role."""
        conn = await psycopg.AsyncConnection.connect(
            settings.database_url, autocommit=True, row_factory=dict_row,
            connect_timeout=settings.agent_db_connect_timeout_seconds,
        )
        await conn.execute(prompts.SET_ROLE)
        return cls(conn)

    async def __aenter__(self) -> Self:
        """Return the registry itself."""
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the connection."""
        await self._conn.close()

    async def held(self, collection_id: UUID) -> set[tuple[str, int]]:
        """Return the collection's pairs in the RAG, queued, or ingesting: none is listed again."""
        cursor = await self._conn.execute(
            prompts.KNOWN, (collection_id, list(prompts.HELD_STATUSES))
        )
        return {(row["arxiv_id"], row["version"]) for row in await cursor.fetchall()}

    async def queue(self, papers: list[ArxivPaper], collection_id: UUID) -> list[ArxivPaper]:
        """Queue the papers for the ingest task; return those newly queued (not already held)."""
        queued = []
        for paper in papers:
            params = (
                paper.arxiv_id, paper.version, collection_id, Jsonb(paper.model_dump(mode="json"))
            )
            cursor = await self._conn.execute(prompts.QUEUE, params)
            if await cursor.fetchall():
                queued.append(paper)
        return queued

    async def status_of(
        self, arxiv_id: str, collection_id: UUID, version: int | None
    ) -> list[PaperRecord]:
        """Return the paper's rows for this collection, newest version first (all or one)."""
        cursor = await self._conn.execute(
            prompts.STATUS_OF, (arxiv_id, collection_id, version, version)
        )
        return [
            PaperRecord(
                arxiv_id=row["arxiv_id"], version=row["version"], status=row["status"],
                error=row["error"], document_id=row["rag_document_id"],
            )
            for row in await cursor.fetchall()
        ]

    async def held_count(self, collection_id: UUID) -> int:
        """Return how many papers the collection holds: in the RAG, queued, or ingesting."""
        cursor = await self._conn.execute(
            prompts.HELD_COUNT, (collection_id, list(prompts.HELD_STATUSES))
        )
        return int((await cursor.fetchall())[0]["n"])

    async def reconcile(self, collection_id: UUID, document_ids: list[UUID]) -> int:
        """Mark the collection's papers whose RAG document is gone as deleted; return the count.

        document_ids is every document the RAG lists for the collection. Only rows that are in the
        RAG (ingested or duplicate) and name a document are checked; queued rows have none yet.
        """
        cursor = await self._conn.execute(
            prompts.RECONCILE, (collection_id, list(prompts.DONE_STATUSES), document_ids)
        )
        return cursor.rowcount

    async def queued_today(self) -> int:
        """Return how many papers questions queued in the last day."""
        cursor = await self._conn.execute(prompts.QUEUED_TODAY)
        return int((await cursor.fetchall())[0]["n"])

    async def claim(
        self, limit: int, stale_seconds: float
    ) -> list[tuple[UUID, ArxivPaper]]:
        """Take up to `limit` queued papers (and ones claimed longer ago than the stale limit).

        Each comes back with its collection and is marked `ingesting`, so a second ingest task
        never takes the same paper.
        """
        cursor = await self._conn.execute(prompts.CLAIM, (stale_seconds, limit))
        return [
            (row["collection_id"], ArxivPaper.model_validate(row["paper"]))
            for row in await cursor.fetchall()
        ]

    async def record(self, outcomes: list[IngestOutcome], collection_id: object) -> None:
        """Save each outcome; a newer ingested version marks the older ones superseded."""
        for outcome in outcomes:
            await self._conn.execute(
                prompts.UPSERT, (
                    outcome.arxiv_id, outcome.version, collection_id, outcome.document_id,
                    outcome.status, outcome.error,
                ),
            )
            if outcome.status in prompts.DONE_STATUSES:
                await self._conn.execute(
                    prompts.SUPERSEDE,
                    (outcome.arxiv_id, outcome.version, collection_id, list(prompts.DONE_STATUSES)),
                )


def not_ingested(papers: list[ArxivPaper], known: set[tuple[str, int]]) -> list[ArxivPaper]:
    """Keep the papers whose (arxiv_id, version) is not in the registry yet."""
    return [paper for paper in papers if (paper.arxiv_id, paper.version) not in known]
