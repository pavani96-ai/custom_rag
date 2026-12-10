"""The registry of ingested arXiv papers (milestone 2): `agents.papers` in PostgreSQL.

One row per (arxiv_id, version). The ingestion worker records each outcome here, so a paper is
never ingested twice and a failed PDF shows with its error. The agents use their own schema and
role (owner, 2026-12-09, an exception to "all SQL through Db"): the connection switches to
`agents_rw`, which can reach nothing but `agents.papers` (migration 0014). Every statement is
parameterized.
"""

from types import TracebackType
from typing import Self

import psycopg
from psycopg.rows import dict_row

from agents.discovery.models import ArxivPaper
from agents.ingestion import IngestOutcome
from app.config.settings import Settings

# These statuses mean the paper is in the RAG: it is not fetched again.
DONE_STATUSES = ("ingested", "duplicate")

SET_ROLE = "SET ROLE agents_rw"
KNOWN = "SELECT arxiv_id, version FROM agents.papers WHERE status = ANY(%s)"
UPSERT = """
INSERT INTO agents.papers (arxiv_id, version, collection_id, rag_document_id, status, error)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (arxiv_id, version) DO UPDATE SET
    collection_id = EXCLUDED.collection_id, rag_document_id = EXCLUDED.rag_document_id,
    status = EXCLUDED.status, error = EXCLUDED.error, ingested_at = now()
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
        cursor = await self._conn.execute(KNOWN, (list(DONE_STATUSES),))
        return {(row["arxiv_id"], row["version"]) for row in await cursor.fetchall()}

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
