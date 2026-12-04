"""Answer questions about a stored dataset: load it read-only, then answer with DuckDB SQL.

The rows are read from PostgreSQL through the rag_readonly role, which can only SELECT. The
model-written SQL then runs on a locked, in-memory DuckDB copy of that table, or of the few
tables a plan step joins (sql_query and duck_tables), never on PostgreSQL.
"""

import ast
from typing import Any
from uuid import UUID

import pandas as pd
import psycopg
from psycopg import sql

from app.config.settings import Settings
from app.rag.structured.sql_query import (
    NOT_FOUND_MARKER,
    TABLE_ANSWER_LEAD,
    DatasetAnswer,
    ask_dataset_sql,
    table_answer,
)

__all__ = [
    "NOT_FOUND_MARKER",
    "TABLE_ANSWER_LEAD",
    "DatasetAnswer",
    "answer_from_dataset",
    "answer_from_datasets",
    "nested_column_notes",
    "load_frame",
    "readonly_connection",
    "table_answer",
]

STATEMENT_TIMEOUT_MS = 15000
# Rows read to find the fields inside list and dict cells, for the planner's table description.
NESTED_SAMPLE_ROWS = 5


def readonly_connection(settings: Settings) -> psycopg.Connection:
    """Open a read-only connection with a statement timeout. Use it as a context manager."""
    return psycopg.connect(
        settings.readonly_database_url,
        autocommit=True,
        options=f"-c default_transaction_read_only=on -c statement_timeout={STATEMENT_TIMEOUT_MS}",
    )


def dataset_table_for(conn: psycopg.Connection, collection_id: UUID, table_name: str) -> int | None:
    """Return the row count of a dataset table in this collection, or None when it is absent."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT row_count FROM dataset_tables WHERE collection_id = %s AND table_name = %s",
            (collection_id, table_name),
        )
        row = cur.fetchone()
    return None if row is None else int(row[0])


def load_frame(conn: psycopg.Connection, table_name: str) -> pd.DataFrame:
    """Read every row of a dataset table into a DataFrame in sheet order, nested cells parsed."""
    query = sql.SQL("SELECT * FROM ds.{} ORDER BY source_row").format(sql.Identifier(table_name))
    with conn.cursor() as cur:
        cur.execute(query)
        names = [column.name for column in cur.description or []]
        frame = pd.DataFrame(cur.fetchall(), columns=names)
    return parse_nested_cells(frame)


def parse_nested_cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn text cells that hold a list or dict literal into real Python lists and dicts.

    DuckDB loading then flattens them into columns and child tables.
    """
    for column in frame.columns:
        frame[column] = frame[column].map(_parse_literal)
    return frame


def _parse_literal(value: Any) -> Any:
    """Return the parsed list or dict for a literal text cell, or the value unchanged."""
    if not isinstance(value, str) or value[:1] not in ("[", "{"):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def answer_from_dataset(
    *,
    settings: Settings,
    llm: Any,
    app_conn: psycopg.Connection,
    collection_id: UUID,
    table_name: str,
    question: str,
    params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer a question about one dataset in a collection. Return None if it is not there.

    params are values from earlier steps, bound as $name parameters in the generated SQL.
    """
    row_count = dataset_table_for(app_conn, collection_id, table_name)
    if row_count is None:
        return None
    with readonly_connection(settings) as readonly:
        frame = load_frame(readonly, table_name)
    return ask_dataset_sql(
        llm=llm,
        frame=frame,
        question=question,
        row_count=row_count,
        params=params,
        retries=settings.table_query_retries,
        timeout_ms=settings.table_sql_timeout_ms,
    )


def answer_from_datasets(
    *,
    settings: Settings,
    llm: Any,
    app_conn: psycopg.Connection,
    collection_id: UUID,
    tables: list[tuple[str, str]],
    question: str,
    params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer one question that joins several datasets. Return None if any is not there.

    tables lists (name in the SQL, internal table name) pairs; the first is the main table.
    """
    counts = [dataset_table_for(app_conn, collection_id, table) for _, table in tables]
    if not tables or any(count is None for count in counts):
        return None
    with readonly_connection(settings) as readonly:
        frames = {name: load_frame(readonly, table) for name, table in tables}
    return ask_dataset_sql(
        llm=llm,
        frames=frames,
        question=question,
        row_count=int(counts[0] or 0),
        params=params,
        retries=settings.table_query_retries,
        timeout_ms=settings.table_sql_timeout_ms,
    )


def nested_column_notes(conn: psycopg.Connection, table_name: str) -> dict[str, str]:
    """Describe the list and dict columns of a dataset by the fields inside them.

    Returns {column name: note}, for example {"items": "list of records with fields sku, qty"},
    read from the first few rows. Plain columns are left out.
    """
    query = sql.SQL("SELECT * FROM ds.{} ORDER BY source_row LIMIT %s").format(
        sql.Identifier(table_name)
    )
    with conn.cursor() as cur:
        cur.execute(query, (NESTED_SAMPLE_ROWS,))
        names = [column.name for column in cur.description or []]
        frame = pd.DataFrame(cur.fetchall(), columns=names)
    frame = parse_nested_cells(frame)
    notes = {}
    for column in frame.columns:
        note = _nested_note(frame[column].tolist())
        if note:
            notes[str(column)] = note
    return notes


def _nested_note(cells: list[Any]) -> str:
    """Name the fields of list or dict cells, or return "" for plain cells."""
    values = [cell for cell in cells if isinstance(cell, (list, dict))]
    if not values:
        return ""
    if all(isinstance(cell, dict) for cell in values):
        return f"record with fields {', '.join(_keys(values))}"
    items = [item for cell in values if isinstance(cell, list) for item in cell]
    records = [item for item in items if isinstance(item, dict)]
    if records:
        return f"list of records with fields {', '.join(_keys(records))}"
    return "list of values"


def _keys(records: list[Any]) -> list[str]:
    """Return the keys of the records, once each, in first-seen order."""
    keys: dict[str, None] = {}
    for record in records:
        if isinstance(record, dict):
            keys.update(dict.fromkeys(str(key) for key in record))
    return list(keys)
