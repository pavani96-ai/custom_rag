"""Tests for the Db wrapper: dict rows, single values, capped tables, row counts, transactions.

PostgreSQL is a fake connection that records statements and returns scripted rows.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from app.db import database
from app.db.database import Db


class ScriptedCursor:
    """Returns the connection's scripted columns and rows, and records each statement."""

    def __init__(self, conn: "ScriptedConnection") -> None:
        """Keep the connection that holds the script and the log."""
        self.conn = conn
        self.description: list[SimpleNamespace] | None = None
        self.rows: list[tuple[Any, ...]] = []
        self.rowcount = -1

    def __enter__(self) -> "ScriptedCursor":
        """Return self so the cursor works as a context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    def execute(self, statement: Any, params: Any = None) -> None:
        """Record the statement and its parameters, then load the scripted result."""
        self.conn.log.append((statement, params))
        columns, self.rows, self.rowcount = self.conn.result
        self.description = [SimpleNamespace(name=name) for name in columns] or None

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return every scripted row."""
        return self.rows

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        """Return the first size scripted rows."""
        return self.rows[:size]

    def fetchone(self) -> tuple[Any, ...] | None:
        """Return the first scripted row, or None."""
        return self.rows[0] if self.rows else None


class ScriptedConnection:
    """A connection with one scripted result: (columns, rows, rowcount)."""

    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]], rowcount: int = -1) -> None:
        """Hold the result every statement returns."""
        self.result = (columns, rows, rowcount)
        self.log: list[tuple[Any, Any]] = []
        self.events: list[str] = []

    def cursor(self) -> ScriptedCursor:
        """Return a new scripted cursor."""
        return ScriptedCursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Record the transaction's start and end."""
        self.events.append("begin")
        yield
        self.events.append("end")


def scripted(columns: list[str], rows: list[tuple[Any, ...]], rowcount: int = -1) -> Db:
    """Return a Db over a scripted connection."""
    return Db(ScriptedConnection(columns, rows, rowcount))  # type: ignore[arg-type]


def test_query_returns_rows_as_dicts_and_passes_params_separately() -> None:
    """Rows come back keyed by column name; values travel as parameters, not in the SQL."""
    db = scripted(["id", "title"], [(1, "A"), (2, "B")])
    rows = db.query("SELECT id, title FROM collections WHERE workspace_id = %s", ("ws",))
    assert rows == [{"id": 1, "title": "A"}, {"id": 2, "title": "B"}]
    assert db.conn.log == [("SELECT id, title FROM collections WHERE workspace_id = %s", ("ws",))]


def test_query_one_and_query_value_return_none_without_a_row() -> None:
    """A lookup that finds nothing is None, not an error."""
    db = scripted(["title"], [])
    assert db.query_one("SELECT title FROM conversations WHERE id = %s", ("c",)) is None
    assert db.query_value("SELECT title FROM conversations WHERE id = %s", ("c",)) is None


def test_query_one_and_query_value_read_the_first_row() -> None:
    """query_one gives the first row as a dict; query_value its first column."""
    db = scripted(["role", "seq"], [("owner", 3), ("viewer", 4)])
    assert db.query_one("SELECT role, seq FROM t") == {"role": "owner", "seq": 3}
    assert db.query_value("SELECT role, seq FROM t") == "owner"


def test_query_table_caps_rows_and_marks_truncation() -> None:
    """Past max_rows the result is cut and flagged; columns keep their order."""
    db = scripted(["a", "b"], [(1, 2), (3, 4), (5, 6)])
    table = db.query_table("SELECT a, b FROM t", None, 2)
    assert table.columns == ["a", "b"]
    assert table.rows == [(1, 2), (3, 4)]
    assert table.truncated
    assert not db.query_table("SELECT a, b FROM t", None, 3).truncated


def test_execute_returns_the_changed_row_count() -> None:
    """execute reports how many rows the statement changed."""
    db = scripted([], [], rowcount=2)
    assert db.execute("DELETE FROM conversations WHERE id = %s", ("c",)) == 2


def test_transaction_wraps_the_block() -> None:
    """Statements inside transaction() run between its begin and end."""
    db = scripted([], [], rowcount=1)
    with db.transaction() as inner:
        inner.execute("UPDATE jobs SET status = %s WHERE id = %s", ("running", "j"))
    assert inner is db
    assert db.conn.events == ["begin", "end"]


def test_connect_db_opens_an_autocommit_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """connect_db passes the URL and options through and always asks for autocommit."""
    captured: dict[str, Any] = {}

    @contextmanager
    def fake_connect(url: str, **kwargs: Any) -> Iterator[str]:
        """Record the connection arguments."""
        captured.update(url=url, **kwargs)
        yield "conn"

    monkeypatch.setattr(database.psycopg, "connect", fake_connect)
    with database.connect_db("postgresql://app@db/rag", connect_timeout=2) as db:
        assert db.conn == "conn"
    assert captured == {"url": "postgresql://app@db/rag", "autocommit": True, "connect_timeout": 2}
