"""One small wrapper over a PostgreSQL connection: db.query, db.query_one, db.execute.

Every call takes the SQL and its parameters separately, so values are always bound by the
driver, never pasted into the text. SQL text is either a plain string or a psycopg
`sql.Composable` (for identifiers such as table and role names). Rows come back as dicts
keyed by column name, except query_table, which keeps column order for table answers.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql

Query = str | sql.Composable
Params = Sequence[Any] | Mapping[str, Any] | None


@dataclass(frozen=True)
class TableRows:
    """Rows of a query in column order, capped at a maximum, and whether more existed."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool


class Db:
    """A PostgreSQL connection with one method per kind of statement."""

    def __init__(self, conn: psycopg.Connection) -> None:
        """Wrap an open connection. The caller owns the connection and closes it."""
        self.conn = conn

    def query(self, query: Query, params: Params = None) -> list[dict[str, Any]]:
        """Run a SELECT (or RETURNING statement) and return every row as a dict."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            names = _column_names(cur)
            return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]

    def query_one(self, query: Query, params: Params = None) -> dict[str, Any] | None:
        """Run a statement and return its first row as a dict, or None when there is none."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            row = cur.fetchone()
            return None if row is None else dict(zip(_column_names(cur), row, strict=True))

    def query_value(self, query: Query, params: Params = None) -> Any | None:
        """Run a statement and return the first column of its first row, or None."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            row = cur.fetchone()
        return None if row is None else row[0]

    def query_table(self, query: Query, params: Params, max_rows: int) -> TableRows:
        """Run a statement and return up to max_rows rows in column order."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchmany(max_rows + 1)
            columns = _column_names(cur)
        return TableRows(columns, rows[:max_rows], len(rows) > max_rows)

    def execute(self, query: Query, params: Params = None) -> int:
        """Run a statement that returns no rows and return the number of rows it changed."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            return cur.rowcount

    def copy_rows(self, statement: sql.Composable, rows: Iterable[Sequence[Any]]) -> None:
        """Stream rows into a table with COPY ... FROM STDIN."""
        with self.conn.cursor() as cur, cur.copy(statement) as copy:
            for row in rows:
                copy.write_row(row)

    @contextmanager
    def transaction(self) -> Iterator["Db"]:
        """Run the block in one transaction (a savepoint when one is already open)."""
        with self.conn.transaction():
            yield self


def _column_names(cur: psycopg.Cursor) -> list[str]:
    """Return the result's column names in order ([] for a statement without a result)."""
    return [column.name for column in cur.description or []]


@contextmanager
def connect_db(database_url: str, **options: Any) -> Iterator[Db]:
    """Open an autocommit connection for the block and close it afterwards."""
    with psycopg.connect(database_url, autocommit=True, **options) as conn:
        yield Db(conn)
