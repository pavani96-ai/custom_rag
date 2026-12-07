"""Per-collection access to dataset tables for model-written SQL.

Each collection has a NOLOGIN role (migration 0008) that can SELECT only that collection's
dataset tables. rag_readonly can read none of them by itself: every read runs inside
collection_session, which switches to the collection's role for one read-only transaction.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

import psycopg
from psycopg import sql

ROLE_PREFIX = "rag_c_"
READONLY_ROLE = "rag_readonly"
# Memory per sort or hash step for model-written SQL, so one query cannot take the server's RAM.
SESSION_WORK_MEM = "64MB"


def collection_role(collection_id: UUID | str) -> str:
    """Return the role name of a collection. It is built from the UUID, never from user text."""
    return f"{ROLE_PREFIX}{UUID(str(collection_id)).hex}"


@contextmanager
def collection_session(
    conn: psycopg.Connection, collection_id: UUID | str, timeout_ms: int
) -> Iterator[psycopg.Cursor]:
    """Yield a cursor in a read-only transaction that can read only this collection's tables.

    The role, time limit, and memory limit are set with SET LOCAL, so they end with the
    transaction. Statements inside run with the collection role's rights only.
    """
    role = sql.Identifier(collection_role(collection_id))
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        cur.execute("SELECT set_config('statement_timeout', %s, true)", (str(int(timeout_ms)),))
        cur.execute("SELECT set_config('work_mem', %s, true)", (SESSION_WORK_MEM,))
        yield cur


def ensure_collection_role(conn: psycopg.Connection, collection_id: UUID | str) -> str:
    """Create the collection's role when it is missing and let rag_readonly switch to it.

    Runs as the app role, which needs CREATEROLE. Returns the role name.
    """
    role = collection_role(collection_id)
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        if cur.fetchone() is not None:
            return role
    try:
        with conn.transaction(), conn.cursor() as cur:
            _create_role(cur, role)
    except psycopg.errors.DuplicateObject:
        pass  # Another ingest created it between the check and the create.
    return role


def _create_role(cur: psycopg.Cursor, role: str) -> None:
    """Create a NOLOGIN role that can use schema ds, and make rag_readonly able to SET it."""
    name = sql.Identifier(role)
    cur.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(name))
    cur.execute(sql.SQL("GRANT USAGE ON SCHEMA ds TO {}").format(name))
    cur.execute(
        sql.SQL("GRANT {} TO {} WITH INHERIT FALSE, SET TRUE").format(
            name, sql.Identifier(READONLY_ROLE)
        )
    )


def grant_table(conn: psycopg.Connection, table_name: str, role: str) -> None:
    """Let the collection role SELECT one dataset table."""
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("GRANT SELECT ON ds.{} TO {}").format(
                sql.Identifier(table_name), sql.Identifier(role)
            )
        )
