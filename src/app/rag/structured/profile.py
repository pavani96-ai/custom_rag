"""Exact facts about a document's stored tables, computed in code for summary questions.

A summary reads text chunks, and a model reading row text cannot count rows or values reliably.
These facts come from the typed tables instead: row counts, value counts for low-cardinality
columns, number ranges, and item totals for list or record cells. No model call is made.
"""

from datetime import date, datetime
from typing import Any
from uuid import UUID

import pandas as pd
import psycopg

from app.config.settings import Settings
from app.rag.structured.access import collection_session
from app.rag.structured.query import load_frame, readonly_connection

PROFILE_HEADING = "Table facts (computed from the stored table, exact):"
MAX_VALUE_COUNTS = 12
MAX_PROFILE_COLUMNS = 60
SYSTEM_COLUMNS = ("source_row",)


def document_tables(
    conn: psycopg.Connection, collection_id: UUID, document_id: str
) -> list[tuple[str, str]]:
    """Return (table_name, sheet_name) for each sheet the document stored, in sheet order."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name, sheet_name FROM dataset_tables
            WHERE collection_id = %s AND document_id = %s
            ORDER BY sheet_name
            """,
            (collection_id, document_id),
        )
        rows = cur.fetchall()
    return [(str(table), str(sheet)) for table, sheet in rows]


def profile_document(
    settings: Settings, conn: psycopg.Connection, collection_id: UUID, document_id: str
) -> str:
    """Return the exact table facts for every sheet of the document, or "" when it has none."""
    tables = document_tables(conn, collection_id, document_id)
    if not tables:
        return ""
    sections = []
    timeout_ms = settings.table_sql_timeout_ms
    with (
        readonly_connection(settings) as readonly,
        collection_session(readonly, collection_id, timeout_ms) as cur,
    ):
        for table_name, sheet_name in tables:
            frame = load_frame(cur, table_name)
            sections.append(profile_frame(sheet_name, frame))
    return "\n\n".join([PROFILE_HEADING, *sections])


def profile_frame(sheet_name: str, frame: pd.DataFrame) -> str:
    """Describe one sheet: its row count, then one line per column with exact figures."""
    data = frame.drop(columns=list(SYSTEM_COLUMNS), errors="ignore")
    lines = [f"Sheet {sheet_name}: {len(data)} rows, {len(data.columns)} columns."]
    for name in list(data.columns)[:MAX_PROFILE_COLUMNS]:
        lines.append(_column_line(str(name), data[name]))
    hidden = len(data.columns) - MAX_PROFILE_COLUMNS
    if hidden > 0:
        lines.append(f"... {hidden} more columns not described.")
    return "\n".join(lines)


def _column_line(name: str, series: pd.Series) -> str:
    """Describe one column, picking the first description that fits its values."""
    if _holds_containers(series):
        return _container_line(name, series)
    present = series.dropna()
    empty = len(series) - len(present)
    if present.nunique() <= MAX_VALUE_COUNTS:
        return _counts_line(name, present, empty)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return _number_line(name, present, empty)
    if len(present) and present.map(_is_date).all():
        return f"- {name}: dates from {min(present)} to {max(present)}, {empty} empty"
    return f"- {name}: {present.nunique()} distinct values, {empty} empty"


def _holds_containers(series: pd.Series) -> bool:
    """True when any cell is a list or a record (dict), such as a visits array."""
    return bool(series.map(lambda value: isinstance(value, (list, dict))).any())


def _container_line(name: str, series: pd.Series) -> str:
    """Describe a column of lists or records by how many items it holds in total."""
    items = sum(len(value) for value in series if isinstance(value, (list, dict)))
    empty = sum(1 for value in series if value is None or value == "")
    return f"- {name}: lists or records, {items} items in total, {empty} empty"


def _counts_line(name: str, present: pd.Series, empty: int) -> str:
    """List each distinct value with its count, most frequent first."""
    counts = present.astype(str).value_counts()
    parts = [f"{value} {count}" for value, count in counts.items()]
    return f"- {name}: " + ", ".join(parts) + f" ({len(present)} non-empty, {empty} empty)"


def _number_line(name: str, present: pd.Series, empty: int) -> str:
    """Give the range, sum, and mean of a numeric column."""
    if not len(present):
        return f"- {name}: no values, {empty} empty"
    mean = float(present.mean())
    return (
        f"- {name}: min {present.min()}, max {present.max()}, "
        f"sum {present.sum()}, mean {mean:,.2f}, {empty} empty"
    )


def _is_date(value: Any) -> bool:
    """True for a date or datetime value."""
    return isinstance(value, (date, datetime))
