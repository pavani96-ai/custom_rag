"""Per-collection access to dataset tables for model-written SQL.

Each collection has a NOLOGIN role (migration 0008) that can SELECT only that collection's
dataset tables. rag_readonly can read none of them by itself: every read runs inside
collection_session (async, the API), which switches to the collection's role for one read-only
transaction. The role setup below runs in the worker, with the sync Db.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import psycopg
from psycopg import sql

from app.db.database import AsyncDb, Db

ROLE_PREFIX = "rag_c_"
READONLY_ROLE = "rag_readonly"


def collection_role(collection_id: UUID | str) -> str:
    """Return the role name of a collection. It is built from the UUID, never from user text."""
    return f"{ROLE_PREFIX}{UUID(str(collection_id)).hex}"


@asynccontextmanager
async def collection_session(
    db: AsyncDb, collection_id: UUID | str, timeout_ms: int, work_mem: str
) -> AsyncIterator[AsyncDb]:
    """Yield the AsyncDb inside a read-only transaction that can read only this collection.

    The role, time limit, and memory per sort or hash step (TABLE_SQL_WORK_MEM, so one query
    cannot take the server's RAM) are set with SET LOCAL, so they end with the transaction.
    Statements inside run with the collection role's rights only.
    """
    role = sql.Identifier(collection_role(collection_id))
    async with db.transaction():
        await db.execute("SET TRANSACTION READ ONLY")
        await db.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        await db.execute(
            "SELECT set_config('statement_timeout', %s, true)", (str(int(timeout_ms)),)
        )
        await db.execute("SELECT set_config('work_mem', %s, true)", (work_mem,))
        yield db


def ensure_collection_role(db: Db, collection_id: UUID | str) -> str:
    """Create the collection's role when it is missing and let rag_readonly switch to it.

    Runs as the app role, which needs CREATEROLE. Returns the role name.
    """
    role = collection_role(collection_id)
    if db.query_one("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)) is not None:
        return role
    try:
        with db.transaction():
            _create_role(db, role)
    except psycopg.errors.DuplicateObject:
        pass  # Another ingest created it between the check and the create.
    return role


def _create_role(db: Db, role: str) -> None:
    """Create a NOLOGIN role that can use schema ds, and make rag_readonly able to SET it."""
    name = sql.Identifier(role)
    db.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(name))
    db.execute(sql.SQL("GRANT USAGE ON SCHEMA ds TO {}").format(name))
    db.execute(
        sql.SQL("GRANT {} TO {} WITH INHERIT FALSE, SET TRUE").format(
            name, sql.Identifier(READONLY_ROLE)
        )
    )


def grant_table(db: Db, table_name: str, role: str) -> None:
    """Let the collection role SELECT one dataset table."""
    db.execute(
        sql.SQL("GRANT SELECT ON ds.{} TO {}").format(
            sql.Identifier(table_name), sql.Identifier(role)
        )
    )
