"""Run-state checkpoints for the research graph (owner, 2026-12-09: a Postgres checkpointer).

LangGraph's `AsyncPostgresSaver` stores the graph state after every step under a `thread_id`: the
conversation's ID, or the question's trace ID when there is none. It holds run state and, since
2026-12-11 (owner), the conversation's memory: the last turns and a rolling summary of the older
ones (`remember` and `condense` in `supervisor/research.py`). Like the paper registry, the
saver uses its own schema and role (`agents`, `agents_rw`; an accepted exception to "all SQL
through Db"): `setup()` runs once on a connection with the normal login to create the saver's
tables, and the saver itself then runs on a pool whose connections switch to `agents_rw`. A
checkpoint holds the question and passages, so `purge_checkpoints` deletes threads whose newest
checkpoint is older than AGENT_CHECKPOINT_TTL_DAYS.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agents.llm import prompts
from app.config.settings import Settings
from app.observability import get_logger

logger = get_logger(__name__)


def connection_kwargs(settings: Settings) -> dict:
    """Return the psycopg settings the saver needs: autocommit, dict rows, the agents path."""
    return {
        "autocommit": True, "row_factory": dict_row, "options": prompts.CHECKPOINT_OPTIONS,
        "connect_timeout": settings.agent_db_connect_timeout_seconds,
    }


async def switch_role(conn: psycopg.AsyncConnection) -> None:
    """Run a pooled connection as agents_rw."""
    await conn.execute(prompts.SET_ROLE)


async def create_tables(settings: Settings) -> None:
    """Create or upgrade the saver's tables, on a connection with the normal login."""
    kwargs = connection_kwargs(settings)
    async with await psycopg.AsyncConnection.connect(settings.database_url, **kwargs) as conn:
        await AsyncPostgresSaver(conn).setup()


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[AsyncPostgresSaver]:
    """Create the tables, then yield a saver over a pool of agents_rw connections."""
    await create_tables(settings)
    pool = AsyncConnectionPool(
        settings.database_url, min_size=1, max_size=settings.agent_checkpoint_pool_size,
        kwargs=connection_kwargs(settings), configure=switch_role, open=False,
    )
    await pool.open(wait=True, timeout=settings.agent_db_connect_timeout_seconds)
    try:
        yield AsyncPostgresSaver(pool)
    finally:
        await pool.close()


async def purge_checkpoints(settings: Settings) -> int:
    """Delete runs whose newest checkpoint is past the retention; return how many runs went."""
    kwargs = connection_kwargs(settings)
    async with await psycopg.AsyncConnection.connect(settings.database_url, **kwargs) as conn:
        await switch_role(conn)
        params = (settings.agent_checkpoint_ttl_days,)
        cursor = await conn.execute(prompts.PURGE_CHECKPOINTS, params)
        row = await cursor.fetchone()
    threads = row["threads"] if row else 0
    logger.info("checkpoints_purged", threads=threads, ttl_days=settings.agent_checkpoint_ttl_days)
    return threads
