"""Exact facts about a document's stored tables, computed in code for summary questions.

A summary reads text chunks, and a model reading row text cannot count rows or values reliably.
These facts come from the typed tables instead: row counts, value counts for low-cardinality
columns, number and date ranges, and item totals for list or record cells. PostgreSQL computes
them with aggregate queries, so no table is loaded into memory. No model call is made.
"""

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql

from app.config.settings import Settings
from app.rag.structured.access import collection_session
from app.rag.structured.parse import KIND_DATE, KIND_NUMERIC
from app.rag.structured.query import readonly_connection

PROFILE_HEADING = "Table facts (computed from the stored table, exact):"
MAX_VALUE_COUNTS = 12
MAX_PROFILE_COLUMNS = 60
# Aggregates per column kind; every column also gets present and distinct counts.
KIND_STATS = {KIND_NUMERIC: ("min", "max", "sum", "mean"), KIND_DATE: ("min", "max")}
STAT_SQL = {
    "present": "count({c})",
    "distinct": "count(DISTINCT {c})",
    "blank": "count(*) FILTER (WHERE {c} IS NULL OR {c}::text = '')",
    "min": "min({c})",
    "max": "max({c})",
    "sum": "sum({c})",
    "mean": "avg({c})",
}


@dataclass(frozen=True)
class StoredColumn:
    """One main-table column: its SQL name, its type, and its child-table item count if nested."""

    name: str
    kind: str
    nested_items: int | None = None


@dataclass(frozen=True)
class StoredTable:
    """One stored sheet of a document and its columns."""

    table_name: str
    sheet_name: str
    columns: list[StoredColumn] = field(default_factory=list)


def document_tables(
    conn: psycopg.Connection, collection_id: UUID, document_id: str
) -> list[StoredTable]:
    """Return each sheet the document stored, in sheet order, with columns and nested items."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.table_name, d.sheet_name, d.columns,
                   COALESCE(jsonb_object_agg(c.column_name, c.row_count)
                            FILTER (WHERE c.column_name IS NOT NULL), '{}'::jsonb)
            FROM dataset_tables d
            LEFT JOIN dataset_child_tables c ON c.dataset_id = d.id
            WHERE d.collection_id = %s AND d.document_id = %s
            GROUP BY d.id
            ORDER BY d.sheet_name
            """,
            (collection_id, document_id),
        )
        rows = cur.fetchall()
    return [_stored_table(*row) for row in rows]


def _stored_table(
    table_name: str, sheet_name: str, columns: list[dict[str, Any]], nested: dict[str, int]
) -> StoredTable:
    """Build a StoredTable from one dataset_tables row and its child-table item counts."""
    stored = [
        StoredColumn(str(c["name"]), str(c.get("type", "")), nested.get(str(c["name"])))
        for c in columns or []
    ]
    return StoredTable(str(table_name), str(sheet_name), stored)


def profile_document(
    settings: Settings, conn: psycopg.Connection, collection_id: UUID, document_id: str
) -> str:
    """Return the exact table facts for every sheet of the document, or "" when it has none."""
    tables = document_tables(conn, collection_id, document_id)
    if not tables:
        return ""
    timeout_ms = settings.table_sql_timeout_ms
    with (
        readonly_connection(settings) as readonly,
        collection_session(readonly, collection_id, timeout_ms) as cur,
    ):
        sections = [profile_table(cur, table) for table in tables]
    return "\n\n".join([PROFILE_HEADING, *sections])


def profile_table(cur: psycopg.Cursor, table: StoredTable) -> str:
    """Describe one sheet: its row count, then one line per column with exact figures."""
    described = table.columns[:MAX_PROFILE_COLUMNS]
    row_count, stats = column_stats(cur, table.table_name, described)
    lines = [f"Sheet {table.sheet_name}: {row_count} rows, {len(table.columns)} columns."]
    for column, values in zip(described, stats, strict=True):
        lines.append(_column_line(cur, table.table_name, column, values, row_count))
    hidden = len(table.columns) - MAX_PROFILE_COLUMNS
    if hidden > 0:
        lines.append(f"... {hidden} more columns not described.")
    return "\n".join(lines)


def column_stats(
    cur: psycopg.Cursor, table_name: str, columns: list[StoredColumn]
) -> tuple[int, list[dict[str, Any]]]:
    """Run one aggregate query over the table; return its row count and each column's stats."""
    names = [_stat_names(column) for column in columns]
    expressions = [sql.SQL("count(*)")]
    for column, stat_names in zip(columns, names, strict=True):
        ident = sql.Identifier(column.name)
        expressions.extend(sql.SQL(STAT_SQL[name]).format(c=ident) for name in stat_names)
    query = sql.SQL("SELECT {} FROM ds.{}").format(
        sql.SQL(", ").join(expressions), sql.Identifier(table_name)
    )
    cur.execute(query)
    row = list(cur.fetchone() or [0])
    return int(row[0]), _split_stats(row[1:], names)


def _stat_names(column: StoredColumn) -> tuple[str, ...]:
    """Name the aggregates one column needs: blanks for nested columns, else counts and ranges."""
    if column.nested_items is not None:
        return ("blank",)
    return ("present", "distinct", *KIND_STATS.get(column.kind, ()))


def _split_stats(values: list[Any], names: list[tuple[str, ...]]) -> list[dict[str, Any]]:
    """Cut the flat result row back into one stats dict per column."""
    stats: list[dict[str, Any]] = []
    position = 0
    for stat_names in names:
        stats.append(dict(zip(stat_names, values[position:], strict=False)))
        position += len(stat_names)
    return stats


def value_counts(cur: psycopg.Cursor, table_name: str, column: str) -> list[tuple[str, int]]:
    """Return each non-empty value of a column with its count, most frequent first."""
    ident = sql.Identifier(column)
    query = sql.SQL(
        "SELECT {c}::text, count(*) FROM ds.{t} WHERE {c} IS NOT NULL "
        "GROUP BY {c} ORDER BY count(*) DESC, {c} LIMIT %s"
    ).format(c=ident, t=sql.Identifier(table_name))
    cur.execute(query, (MAX_VALUE_COUNTS,))
    return [(str(value), int(count)) for value, count in cur.fetchall()]


def _column_line(
    cur: psycopg.Cursor,
    table_name: str,
    column: StoredColumn,
    stats: dict[str, Any],
    row_count: int,
) -> str:
    """Describe one column, picking the first description that fits its values."""
    name = column.name
    if column.nested_items is not None:
        return _nested_line(name, column.nested_items, int(stats["blank"]))
    present = int(stats["present"])
    distinct = int(stats["distinct"])
    empty = row_count - present
    if distinct <= MAX_VALUE_COUNTS:
        return _counts_line(name, value_counts(cur, table_name, name), present, empty)
    if column.kind == KIND_NUMERIC:
        return _number_line(name, stats, empty)
    if column.kind == KIND_DATE:
        return f"- {name}: dates from {stats['min']} to {stats['max']}, {empty} empty"
    return f"- {name}: {distinct} distinct values, {empty} empty"


def _nested_line(name: str, items: int, empty: int) -> str:
    """Describe a column of lists or records by how many items its child table holds."""
    return f"- {name}: lists or records, {items} items in total, {empty} empty"


def _counts_line(name: str, counts: list[tuple[str, int]], present: int, empty: int) -> str:
    """List each distinct value with its count, most frequent first."""
    parts = [f"{value} {count}" for value, count in counts]
    return f"- {name}: " + ", ".join(parts) + f" ({present} non-empty, {empty} empty)"


def _number_line(name: str, stats: dict[str, Any], empty: int) -> str:
    """Give the range, sum, and mean of a numeric column."""
    mean = float(stats["mean"])
    return (
        f"- {name}: min {stats['min']}, max {stats['max']}, "
        f"sum {stats['sum']}, mean {mean:,.2f}, {empty} empty"
    )
