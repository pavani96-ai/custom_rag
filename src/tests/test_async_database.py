"""Tests for AsyncDb: the same behavior as Db, awaited. The connection is a scripted fake."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from app.db import database
from app.db.database import AsyncDb


class ScriptedCursor:
    """Returns the connection's scripted columns and rows, and records each statement."""

    def __init__(self, conn: "ScriptedConnection") -> None:
        """Keep the connection that holds the script and the log."""
        self.conn = conn
        self.description: list[SimpleNamespace] | None = None
        self.rows: list[tuple[Any, ...]] = []
        self.rowcount = -1

    async def __aenter__(self) -> "ScriptedCursor":
        """Return self so the cursor works as an async context manager."""
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    async def execute(self, statement: Any, params: Any = None) -> None:
        """Record the statement and its parameters, then load the scripted result."""
        self.conn.log.append((statement, params))
        columns, self.rows, self.rowcount = self.conn.result
        self.description = [SimpleNamespace(name=name) for name in columns] or None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        """Return every scripted row."""
        return self.rows

    async def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        """Return the first size scripted rows."""
        return self.rows[:size]

    async def fetchone(self) -> tuple[Any, ...] | None:
        """Return the first scripted row, or None."""
        return self.rows[0] if self.rows else None


class ScriptedConnection:
    """A connection with one scripted result: (columns, rows, rowcount)."""

    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]], rowcount: int = -1) -> None:
        """Hold the result every statement returns."""
        self.result = (columns, rows, rowcount)
        self.log: list[tuple[Any, Any]] = []
        self.events: list[str] = []
        self.closed = False

    def cursor(self) -> ScriptedCursor:
        """Return a new scripted cursor."""
        return ScriptedCursor(self)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """Record the transaction's start and end."""
        self.events.append("begin")
        yield
        self.events.append("end")

    async def __aenter__(self) -> "ScriptedConnection":
        """Return self so the connection works as an async context manager."""
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Record that the connection was closed."""
        self.closed = True


def scripted(columns: list[str], rows: list[tuple[Any, ...]], rowcount: int = -1) -> AsyncDb:
    """Return an AsyncDb over a scripted connection."""
    return AsyncDb(ScriptedConnection(columns, rows, rowcount))  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_query_returns_rows_as_dicts_and_passes_params_separately() -> None:
    """Rows come back keyed by column name; values travel as parameters, not in the SQL."""
    db = scripted(["id", "title"], [(1, "A"), (2, "B")])
    rows = await db.query("SELECT id, title FROM collections WHERE workspace_id = %s", ("ws",))
    assert rows == [{"id": 1, "title": "A"}, {"id": 2, "title": "B"}]
    assert db.conn.log == [("SELECT id, title FROM collections WHERE workspace_id = %s", ("ws",))]


@pytest.mark.anyio
async def test_query_table_caps_rows_and_marks_truncation() -> None:
    """Past max_rows the result is cut and flagged; columns keep their order."""
    db = scripted(["a", "b"], [(1, 2), (3, 4), (5, 6)])
    table = await db.query_table("SELECT a, b FROM t", None, 2)
    assert table.columns == ["a", "b"]
    assert table.rows == [(1, 2), (3, 4)]
    assert table.truncated
    assert not (await db.query_table("SELECT a, b FROM t", None, 3)).truncated


@pytest.mark.anyio
async def test_transaction_wraps_the_block() -> None:
    """Statements inside transaction() run between its begin and end."""
    db = scripted([], [], rowcount=1)
    async with db.transaction() as inner:
        await inner.execute("UPDATE jobs SET status = %s WHERE id = %s", ("running", "j"))
    assert inner is db
    assert db.conn.events == ["begin", "end"]


@pytest.mark.anyio
async def test_connect_async_db_opens_an_autocommit_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """connect_async_db passes the URL and options through, asks for autocommit, and closes."""
    captured: dict[str, Any] = {}
    conn = ScriptedConnection([], [])

    async def fake_connect(url: str, **kwargs: Any) -> ScriptedConnection:
        """Record the connection arguments."""
        captured.update(url=url, **kwargs)
        return conn

    monkeypatch.setattr(database.psycopg.AsyncConnection, "connect", fake_connect)
    async with database.connect_async_db("postgresql://app@db/rag", connect_timeout=2) as db:
        assert db.conn is conn
        assert not conn.closed
    assert conn.closed
    assert captured == {"url": "postgresql://app@db/rag", "autocommit": True, "connect_timeout": 2}
