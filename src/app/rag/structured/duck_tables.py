"""Copy datasets into a locked, in-memory DuckDB and run one model-written SELECT on them.

The data stays in PostgreSQL; this is a throwaway copy per question. The model only sees the
tables copied for this question (one dataset, or the few a plan step joins), so its SQL cannot
reach other collections, files, or the network. Nested cells are flattened on the way in,
because models write flat SQL far more reliably than nested SQL:
- a dict cell becomes columns named <column>_<key> on the main table
- a list of dicts becomes a child table <column>(source_row, <flattened keys>)
- a list of plain values becomes a child table <column>(source_row, value)
With one dataset the main table is t and child tables are named after their column. With
several, each main table has its own name and its child tables are named <main>_<column>.
"""

import datetime
import json
import re
import threading
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import duckdb
import numpy as np
import pandas as pd

MAIN_TABLE = "t"
ROW_KEY = "source_row"
MEMORY_LIMIT = "512MB"
# Text columns with at most this many distinct values list them in the prompt, so the model can
# filter on an exact value (Store Manager) instead of a pattern that also matches others.
MAX_LISTED_VALUES = 12
MAX_VALUE_CHARS = 40
PARAM_PATTERN = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


class UnsafeQueryError(ValueError):
    """The model's reply is not exactly one SELECT statement."""


@dataclass
class TableData:
    """One table for DuckDB: its name, its parent table (for child tables), and its rows."""

    name: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    parent: str | None = None

    def add_column(self, name: str) -> None:
        """Remember a column name once, in first-seen order."""
        if name not in self.columns:
            self.columns.append(name)

    def frame(self) -> pd.DataFrame:
        """Return the rows as a DataFrame with every column, each normalized for DuckDB."""
        frame = pd.DataFrame(self.rows, columns=self.columns)
        for column in frame.columns:
            frame[column] = normalize_column(frame[column])
        return frame


@dataclass(frozen=True)
class QueryResult:
    """Column names and rows of a finished SELECT, and whether the row cap cut it short."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool


def safe_name(text: str) -> str:
    """Turn a dict key or column name into a lowercase identifier of letters, digits, and _."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower()
    return name if name and not name[0].isdigit() else f"c_{name}"


def flatten_dict(value: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Flatten nested dicts into one level, joining keys with _. Lists become JSON text."""
    flat: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}_{safe_name(key)}" if prefix else safe_name(key)
        if isinstance(item, dict):
            flat.update(flatten_dict(item, name))
        elif isinstance(item, list):
            flat[name] = json.dumps(item, default=str)
        else:
            flat[name] = item
    return flat


def cell_shape(column: pd.Series) -> str:
    """Return dict, dict_list, value_list, or plain for the non-empty cells of a column."""
    values = [value for value in column if not _is_missing(value)]
    if values and all(isinstance(value, dict) for value in values):
        return "dict"
    if not values or not all(isinstance(value, list) for value in values):
        return "plain"
    items = [item for value in values for item in value]
    if items and all(isinstance(item, dict) for item in items):
        return "dict_list"
    if all(not isinstance(item, (dict, list)) for item in items):
        return "value_list"
    return "plain"


def split_tables(frame: pd.DataFrame, main_name: str = MAIN_TABLE) -> list[TableData]:
    """Split a parsed frame into the main table and one child table per list column."""
    frame = frame.copy()
    if ROW_KEY not in frame.columns:
        frame.insert(0, ROW_KEY, range(1, len(frame) + 1))
    shapes = {column: cell_shape(frame[column]) for column in frame.columns}
    main = TableData(main_name)
    for column, shape in shapes.items():
        if shape == "plain":
            main.add_column(safe_name(column))
    children = {
        column: _new_child(column, shape, main_name)
        for column, shape in shapes.items()
        if shape in ("dict_list", "value_list")
    }
    for record in frame.to_dict("records"):
        main.rows.append(_main_row(record, shapes, main))
        for column, child in children.items():
            _add_child_rows(child, record[ROW_KEY], record[column], shapes[column])
    return [main, *children.values()]


def _new_child(column: str, shape: str, main_name: str) -> TableData:
    """Start a child table named after its column, prefixed by its main table when not t."""
    name = safe_name(column)
    if main_name != MAIN_TABLE:
        name = f"{main_name}_{name}"
    elif name == MAIN_TABLE:
        name = f"{name}_items"
    columns = [ROW_KEY, "value"] if shape == "value_list" else [ROW_KEY]
    return TableData(name, columns=columns, parent=main_name)


def _main_row(record: dict[str, Any], shapes: dict[str, str], main: TableData) -> dict[str, Any]:
    """Build one main-table row: plain cells as they are, dict cells spread into columns."""
    row: dict[str, Any] = {}
    for column, shape in shapes.items():
        value = record[column]
        if shape == "plain":
            row[safe_name(column)] = _plain_cell(value)
        elif shape == "dict" and isinstance(value, dict):
            for name, item in flatten_dict(value, safe_name(column)).items():
                main.add_column(name)
                row[name] = item
    return row


def _plain_cell(value: Any) -> Any:
    """Keep scalars; write lists and dicts in a mixed column as JSON text."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, default=str)
    return value


def _add_child_rows(child: TableData, row_key: Any, value: Any, shape: str) -> None:
    """Add one child row per list item, keyed to the parent row."""
    if not isinstance(value, list):
        return
    for item in value:
        if shape == "dict_list":
            flat = flatten_dict(item, "")
            for name in flat:
                child.add_column(name)
            child.rows.append({ROW_KEY: row_key, **flat})
        else:
            child.rows.append({ROW_KEY: row_key, "value": item})


def normalize_column(column: pd.Series) -> pd.Series:
    """Give DuckDB one type per column: whole numbers as integers, other numbers as float,
    dates as dates, and mixed values as text.
    """
    values = [value for value in column if not _is_missing(value)]
    if not values:
        return column.astype("object")
    if all(_is_whole_number(value) for value in values):
        return column.map(lambda value: None if _is_missing(value) else int(value)).astype("Int64")
    if all(_is_number(value) for value in values):
        return pd.to_numeric(column.map(_to_float), errors="coerce")
    if all(isinstance(value, (datetime.date, pd.Timestamp)) for value in values):
        return pd.to_datetime(column, errors="coerce")
    if all(isinstance(value, bool) for value in values):
        return column.astype("boolean")
    return column.map(lambda value: None if _is_missing(value) else str(value))


def _is_missing(value: Any) -> bool:
    """True for None and NaN-like cells."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT


def _is_number(value: Any) -> bool:
    """True for ints, floats, and decimals, but not booleans."""
    return isinstance(value, (int, float, Decimal, np.number)) and not isinstance(value, bool)


def _is_whole_number(value: Any) -> bool:
    """True for ints and whole decimals such as Decimal("73"); floats stay floats."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return True
    return isinstance(value, Decimal) and value.is_finite() and value == value.to_integral_value()


def _to_float(value: Any) -> float | None:
    """Return the cell as a float, or None when it is missing."""
    return None if _is_missing(value) else float(value)


def build_database(tables: list[TableData]) -> duckdb.DuckDBPyConnection:
    """Load the tables into a new in-memory DuckDB, then lock it before any model SQL runs."""
    con = duckdb.connect(":memory:")
    for table in tables:
        con.register("incoming", table.frame())
        con.execute(f'CREATE TABLE "{table.name}" AS SELECT * FROM incoming')
        con.unregister("incoming")
    lock_down(con)
    return con


def lock_down(con: duckdb.DuckDBPyConnection) -> None:
    """Block files, network, extensions, and ATTACH; cap memory and threads; freeze settings."""
    con.execute("SET enable_external_access = false")
    con.execute(f"SET memory_limit = '{MEMORY_LIMIT}'")
    con.execute("SET threads = 1")
    con.execute("SET lock_configuration = true")


def single_select(con: duckdb.DuckDBPyConnection, text: str) -> str:
    """Return the statement when the text is exactly one SELECT; raise UnsafeQueryError if not."""
    statements = con.extract_statements(text)
    if len(statements) != 1:
        raise UnsafeQueryError(f"Write exactly one statement, not {len(statements)}.")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise UnsafeQueryError("Write a SELECT statement only.")
    return text.strip().rstrip(";")


def used_params(text: str, params: dict[str, Any]) -> dict[str, Any]:
    """Return only the parameters the SQL names, since DuckDB rejects unused ones."""
    names = set(PARAM_PATTERN.findall(text))
    return {name: value for name, value in params.items() if name in names}


def run_select(
    con: duckdb.DuckDBPyConnection,
    text: str,
    params: dict[str, Any],
    timeout_ms: int,
    max_rows: int,
) -> QueryResult:
    """Run one checked SELECT with bound parameters, stopping it when it passes the time limit."""
    statement = single_select(con, text)
    timer = threading.Timer(timeout_ms / 1000, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(statement, used_params(statement, params))
        rows = cursor.fetchmany(max_rows + 1)
    finally:
        timer.cancel()
    columns = [column[0] for column in cursor.description or []]
    return QueryResult(columns=columns, rows=rows[:max_rows], truncated=len(rows) > max_rows)


def describe_tables(con: duckdb.DuckDBPyConnection, tables: list[TableData], samples: int) -> str:
    """Describe each table for the prompt: columns, DuckDB types, short value lists, samples."""
    parts = []
    for table in tables:
        info = con.execute(f'DESCRIBE "{table.name}"').fetchall()
        columns = "\n".join(_column_line(con, table.name, row[0], row[1]) for row in info)
        sample = con.execute(f'SELECT * FROM "{table.name}" LIMIT {int(samples)}').fetchall()
        rows = "\n".join(f"  {row}" for row in sample)
        joins = "" if table.parent is None else f" (join to {table.parent} on {ROW_KEY})"
        parts.append(f"Table {table.name}{joins}:\n{columns}\n  Sample rows:\n{rows}")
    return "\n\n".join(parts)


def _column_line(con: duckdb.DuckDBPyConnection, table: str, column: str, kind: str) -> str:
    """Describe one column; a text column with few distinct values lists them."""
    line = f"  - {column} ({kind})"
    if kind != "VARCHAR":
        return line
    values = con.execute(
        f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL '
        f'ORDER BY 1 LIMIT {MAX_LISTED_VALUES + 1}'
    ).fetchall()
    if not values or len(values) > MAX_LISTED_VALUES:
        return line
    return f"{line} values: {', '.join(repr(str(row[0])[:MAX_VALUE_CHARS]) for row in values)}"
