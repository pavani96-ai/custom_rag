"""The registry of ingested arXiv papers (milestone 2): `agents.papers` in PostgreSQL.

One row per (arxiv_id, version). The ingestion worker records each outcome here, so a paper is
never ingested twice and a failed PDF shows with its error. The same table is the queue for
papers a question asked for (2026-12-10): `queue` adds them as `queued`, the ingest task
`claim`s them and records the outcome. The agents use their own schema and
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

from agents.papers.arxiv.models import ArxivPaper
from agents.papers.ingestion import IngestOutcome
from app.config.settings import Settings

# These statuses mean the paper is in the RAG: it is not fetched again.
DONE_STATUSES = ("ingested", "duplicate")
# These mean it is in the RAG or on its way there: it is not queued or listed for ingest again.
HELD_STATUSES = (*DONE_STATUSES, "queued", "ingesting")

SET_ROLE = "SET ROLE agents_rw"
KNOWN = "SELECT arxiv_id, version FROM agents.papers WHERE status = ANY(%s)"
UPSERT = """
INSERT INTO agents.papers (arxiv_id, version, collection_id, rag_document_id, status, error)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (arxiv_id, version) DO UPDATE SET
    collection_id = EXCLUDED.collection_id, rag_document_id = EXCLUDED.rag_document_id,
    status = EXCLUDED.status, error = EXCLUDED.error, ingested_at = now()
"""
QUEUE = """
INSERT INTO agents.papers (arxiv_id, version, collection_id, status, source, paper)
VALUES (%s, %s, %s, 'queued', 'question', %s)
ON CONFLICT (arxiv_id, version) DO UPDATE SET
    collection_id = EXCLUDED.collection_id, status = 'queued', source = 'question',
    paper = EXCLUDED.paper, error = NULL, ingested_at = now()
WHERE agents.papers.status IN ('failed', 'timeout')
RETURNING arxiv_id
"""
# Rows a question queued in the last day (the time of the last change, so a paper that finished
# today counts today: a slight overcount, never an undercount).
QUEUED_TODAY = """
SELECT count(*) AS n FROM agents.papers
WHERE source = 'question' AND ingested_at > now() - interval '1 day'
"""
CLAIM = """
UPDATE agents.papers SET status = 'ingesting', ingested_at = now()
WHERE (arxiv_id, version) IN (
    SELECT arxiv_id, version FROM agents.papers
    WHERE paper IS NOT NULL AND (
        status = 'queued'
        OR (status = 'ingesting' AND ingested_at < now() - make_interval(secs => %s))
    )
    ORDER BY ingested_at LIMIT %s FOR UPDATE SKIP LOCKED
)
RETURNING collection_id, paper
"""
SUPERSEDE = """
UPDATE agents.papers SET status = 'superseded'
WHERE arxiv_id = %s AND version < %s AND status = ANY(%s)
"""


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
        await conn.execute(SET_ROLE)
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

    async def ingested(self) -> set[tuple[str, int]]:
        """Return the (arxiv_id, version) pairs that are already in the RAG."""
        return await self._pairs(DONE_STATUSES)

    async def held(self) -> set[tuple[str, int]]:
        """Return the pairs in the RAG or queued or being ingested: none is listed again."""
        return await self._pairs(HELD_STATUSES)

    async def _pairs(self, statuses: tuple[str, ...]) -> set[tuple[str, int]]:
        """Return the (arxiv_id, version) pairs whose status is one of `statuses`."""
        cursor = await self._conn.execute(KNOWN, (list(statuses),))
        return {(row["arxiv_id"], row["version"]) for row in await cursor.fetchall()}

    async def queue(self, papers: list[ArxivPaper], collection_id: UUID) -> list[ArxivPaper]:
        """Queue the papers for the ingest task; return those newly queued (not already held)."""
        queued = []
        for paper in papers:
            params = (
                paper.arxiv_id, paper.version, collection_id, Jsonb(paper.model_dump(mode="json"))
            )
            cursor = await self._conn.execute(QUEUE, params)
            if await cursor.fetchall():
                queued.append(paper)
        return queued

    async def queued_today(self) -> int:
        """Return how many papers questions queued in the last day."""
        cursor = await self._conn.execute(QUEUED_TODAY)
        return int((await cursor.fetchall())[0]["n"])

    async def claim(
        self, limit: int, stale_seconds: float
    ) -> list[tuple[UUID, ArxivPaper]]:
        """Take up to `limit` queued papers (and ones claimed longer ago than the stale limit).

        Each comes back with its collection and is marked `ingesting`, so a second ingest task
        never takes the same paper.
        """
        cursor = await self._conn.execute(CLAIM, (stale_seconds, limit))
        return [
            (row["collection_id"], ArxivPaper.model_validate(row["paper"]))
            for row in await cursor.fetchall()
        ]

    async def record(self, outcomes: list[IngestOutcome], collection_id: object) -> None:
        """Save each outcome; a newer ingested version marks the older ones superseded."""
        for outcome in outcomes:
            await self._conn.execute(
                UPSERT, (
                    outcome.arxiv_id, outcome.version, collection_id, outcome.document_id,
                    outcome.status, outcome.error,
                ),
            )
            if outcome.status in DONE_STATUSES:
                await self._conn.execute(
                    SUPERSEDE, (outcome.arxiv_id, outcome.version, list(DONE_STATUSES))
                )


def not_ingested(papers: list[ArxivPaper], known: set[tuple[str, int]]) -> list[ArxivPaper]:
    """Keep the papers whose (arxiv_id, version) is not in the registry yet."""
    return [paper for paper in papers if (paper.arxiv_id, paper.version) not in known]
