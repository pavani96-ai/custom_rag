"""Table files at ingest: parse uploads, flatten nested cells, and store typed tables.

A CSV, XLSX, XLS, or JSON upload is parsed into typed sheets with import warnings. Nested cells
(lists and records) are stored a second time as child tables joined to the main table on
source_row, because models write flat SQL far more reliably than SQL over nested values:
- a list of records becomes one child row per record, one column per (flattened) field
- a list of plain values becomes one child row per value, in a column named value
- a record (dict) becomes one child row, one column per (flattened) field
The main table keeps the original cell text. Each sheet is stored in the ds schema, replacing
any earlier copy, and every table is readable only by its collection's role (see access).
"""

import ast
import io
import json
import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
from psycopg import sql
from psycopg.types.json import Jsonb

from app.config.settings import Settings
from app.db.database import Db
from app.db.dataset_access import ensure_collection_role, grant_table
from app.exception_handling.exceptions import DatasetLimitError
from app.observability.logs import get_logger

# Parsing: uploads into typed sheets.

TABULAR_SUFFIXES = frozenset({".csv", ".xlsx", ".xls", ".json"})
KIND_NUMERIC = "numeric"
KIND_DATE = "date"
KIND_TEXT = "text"
# Names the loader reserves for its own columns.
RESERVED_NAMES = frozenset({"source_row"})
MAX_NAME_LENGTH = 50
# Text columns with at most this many distinct values store them, so the SQL prompt can list them
# and the model filters on an exact value (Store Manager) instead of a pattern.
MAX_LISTED_VALUES = 12
THOUSANDS_PATTERN = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
# Cells read as missing only in number and date columns. Files are read with every cell as
# written (pandas' default missing values are off), so a text value such as the ticker "NA"
# stays a value.
MISSING_MARKERS = frozenset({"NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "#N/A"})


@dataclass(frozen=True)
class ColumnSpec:
    """One column: its safe SQL name, header, type, blank-cell count, and short value list.

    values holds the distinct values of a text column with at most MAX_LISTED_VALUES of them.
    """

    name: str
    label: str
    kind: str
    nulls: int
    values: tuple[str, ...] = ()


@dataclass(frozen=True)
class Sheet:
    """One sheet with typed rows. Rows exclude source_row, which the loader numbers."""

    name: str
    columns: list[ColumnSpec]
    rows: list[tuple[Any, ...]]
    warnings: list[str]


def is_table_file(name: str) -> bool:
    """Return True for a table file name or storage key (CSV, XLSX, XLS, JSON)."""
    return is_tabular_suffix(PurePosixPath(name).suffix)


def is_tabular_suffix(suffix: str) -> bool:
    """Return True when the file suffix holds tabular data."""
    return suffix.lower() in TABULAR_SUFFIXES


def parse_tabular(data: bytes, suffix: str, max_rows: int, max_columns: int) -> list[Sheet]:
    """Read every sheet of the file and return them with typed rows and warnings."""
    frames = _read_frames(data, suffix.lower())
    return [_build_sheet(name, frame, max_rows, max_columns) for name, frame in frames.items()]


def _read_frames(data: bytes, suffix: str) -> dict[str, pd.DataFrame]:
    """Return the text frames of a file keyed by sheet name. Every cell is text or None."""
    if suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        return {"data": _text_frame(frame)}
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str, keep_default_na=False)
        return {name: _text_frame(frame) for name, frame in sheets.items()}
    return {"data": _text_frame(_json_frame(data))}


def _json_frame(data: bytes) -> pd.DataFrame:
    """Flatten a JSON array of objects into one frame. Other JSON shapes are rejected."""
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("JSON uploads must be an array of objects.")
    return pd.json_normalize(payload)


def _text_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert every cell to stripped text, with blanks as None."""
    return frame.map(_cell_text)


def _cell_text(value: Any) -> str | None:
    """Return the stripped text of a cell, or None for a missing or blank cell."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def _build_sheet(name: str, frame: pd.DataFrame, max_rows: int, max_columns: int) -> Sheet:
    """Type each column and transpose the cells into rows, applying the size limits."""
    _check_limits(name, frame, max_rows, max_columns)
    if frame.empty or frame.shape[1] == 0:
        return Sheet(name, [], [], [f"sheet '{name}' has no rows and was not stored."])
    warnings: list[str] = []
    specs: list[ColumnSpec] = []
    converted: list[list[Any]] = []
    used_names = set(RESERVED_NAMES)
    for label, values in frame.items():
        spec, column = typed_column(str(label), values.tolist(), used_names)
        specs.append(spec)
        converted.append(column)
        warnings.extend(_column_warnings(spec))
    rows = [tuple(column[i] for column in converted) for i in range(len(frame))]
    return Sheet(name, specs, rows, warnings)


def _check_limits(name: str, frame: pd.DataFrame, max_rows: int, max_columns: int) -> None:
    """Refuse sheets over the row or column limit so no data is silently cut."""
    if len(frame) > max_rows:
        raise DatasetLimitError(f"sheet '{name}' has {len(frame)} rows; the limit is {max_rows}.")
    if frame.shape[1] > max_columns:
        raise DatasetLimitError(
            f"sheet '{name}' has {frame.shape[1]} columns; the limit is {max_columns}."
        )


def typed_column(
    label: str, cells: list[Any], used_names: set[str]
) -> tuple[ColumnSpec, list[Any]]:
    """Choose the column type from its non-blank cells and convert every cell to that type."""
    name = _safe_name(label, used_names)
    present = [cell for cell in cells if not _is_missing(cell)]
    if present and all(_as_decimal(cell) is not None for cell in present):
        converted = [None if _is_missing(c) else _as_decimal(c) for c in cells]
        kind = KIND_NUMERIC
    elif present and all(_as_date(cell) is not None for cell in present):
        converted = [None if _is_missing(c) else _as_date(c) for c in cells]
        kind = KIND_DATE
    else:
        converted = cells
        kind = KIND_TEXT
    nulls = sum(1 for value in converted if value is None)
    values = listed_values(converted) if kind == KIND_TEXT else ()
    return ColumnSpec(name, label, kind, nulls, values), converted


def _is_missing(cell: Any) -> bool:
    """Return True for a blank cell or a missing marker such as 'N/A' (number and date columns)."""
    return cell is None or cell in MISSING_MARKERS


def listed_values(cells: list[Any]) -> tuple[str, ...]:
    """Return the sorted distinct values of a text column, or () when there are too many."""
    distinct = {str(cell) for cell in cells if cell is not None}
    if len(distinct) > MAX_LISTED_VALUES:
        return ()
    return tuple(sorted(distinct))


def _as_decimal(text: str) -> Decimal | None:
    """Parse a plain or thousands-separated number exactly, or return None."""
    candidate = text.replace(",", "") if THOUSANDS_PATTERN.match(text) else text
    try:
        value = Decimal(candidate)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _as_date(text: str) -> date | None:
    """Parse an ISO date, or an ISO timestamp at midnight, into a date. Otherwise None."""
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.date() if parsed.time() == time(0) else None


def _safe_name(label: str, used_names: set[str]) -> str:
    """Make a lowercase SQL identifier from a header and keep names unique within the sheet."""
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:MAX_NAME_LENGTH] or "column"
    if slug[0].isdigit():
        slug = f"c_{slug}"
    name, counter = slug, 2
    while name in used_names:
        name = f"{slug}_{counter}"
        counter += 1
    used_names.add(name)
    return name


def _column_warnings(spec: ColumnSpec) -> list[str]:
    """Describe what the import did to a column so users can check it."""
    if spec.nulls and spec.kind == KIND_NUMERIC:
        return [f"column '{spec.label}': {spec.nulls} blank cells stored as NULL."]
    return []


# Flattening: nested cells into child tables.

MAIN_TABLE = "t"
ROW_KEY = "source_row"
VALUE_COLUMN = "value"
SHAPE_PLAIN = "plain"
SHAPE_DICT = "dict"
SHAPE_DICT_LIST = "dict_list"
SHAPE_VALUE_LIST = "value_list"
NESTED_SHAPES = (SHAPE_DICT, SHAPE_DICT_LIST, SHAPE_VALUE_LIST)


@dataclass
class ChildRows:
    """The rows of one child table, before typing: its source column, fields, and rows."""

    column: str
    shape: str
    fields: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add_field(self, name: str) -> None:
        """Remember a field name once, in first-seen order."""
        if name not in self.fields:
            self.fields.append(name)


def safe_name(text: str) -> str:
    """Turn a dict key or column name into a lowercase identifier of letters, digits, and _."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower()
    return name if name and not name[0].isdigit() else f"c_{name}"


def child_name(column: str, main_name: str = MAIN_TABLE) -> str:
    """Name a child table for SQL: its column, prefixed by its main table when that is not t."""
    name = safe_name(column)
    if main_name != MAIN_TABLE:
        return f"{main_name}_{name}"
    return f"{name}_items" if name == MAIN_TABLE else name


def parse_literal(value: Any) -> Any:
    """Return the list or dict a text cell spells out, or the value unchanged."""
    if not isinstance(value, str) or value[:1] not in ("[", "{"):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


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


def cell_shape(cells: Sequence[Any]) -> str:
    """Return dict, dict_list, value_list, or plain for the non-empty cells of a column."""
    values = [value for value in cells if value is not None]
    if values and all(isinstance(value, dict) for value in values):
        return SHAPE_DICT
    if not values or not all(isinstance(value, list) for value in values):
        return SHAPE_PLAIN
    items = [item for value in values for item in value]
    if items and all(isinstance(item, dict) for item in items):
        return SHAPE_DICT_LIST
    if all(not isinstance(item, (dict, list)) for item in items):
        return SHAPE_VALUE_LIST
    return SHAPE_PLAIN


def nested_children(column: str, cells: Sequence[Any]) -> ChildRows | None:
    """Return the child rows of one column, or None when its cells are not nested.

    cells are the stored cell values in sheet order; row n is source_row n + 1.
    """
    parsed = [parse_literal(cell) for cell in cells]
    shape = cell_shape(parsed)
    if shape not in NESTED_SHAPES:
        return None
    child = ChildRows(column=column, shape=shape)
    if shape == SHAPE_VALUE_LIST:
        child.add_field(VALUE_COLUMN)
    for number, value in enumerate(parsed, start=1):
        _add_child_rows(child, number, value)
    return child


def _add_child_rows(child: ChildRows, row_key: int, value: Any) -> None:
    """Add the child rows of one cell, keyed to its main-table row."""
    if child.shape == SHAPE_DICT and isinstance(value, dict):
        _add_record(child, row_key, value)
        return
    if not isinstance(value, list):
        return
    for item in value:
        if child.shape == SHAPE_DICT_LIST:
            _add_record(child, row_key, item)
        else:
            child.rows.append({ROW_KEY: row_key, VALUE_COLUMN: item})


def _add_record(child: ChildRows, row_key: int, record: dict[str, Any]) -> None:
    """Add one record as a child row with flattened fields."""
    flat = flatten_dict(record, "")
    for name in flat:
        child.add_field(name)
    child.rows.append({ROW_KEY: row_key, **flat})


def cell_text(value: Any) -> str | None:
    """Write a child cell as text for typing: None stays None, everything else is str()."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# Loading: typed tables in the ds schema.

logger = get_logger(__name__)

SQL_TYPES = {KIND_NUMERIC: "NUMERIC", KIND_DATE: "DATE", KIND_TEXT: "TEXT"}


def dataset_id_for(document_id: str, sheet_name: str) -> uuid.UUID:
    """Derive a stable ID per document sheet, so a retry replaces the same table."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"dataset|{document_id}|{sheet_name}")


def table_name_for(dataset_id: uuid.UUID) -> str:
    """Return the table name for a dataset. It is built from a UUID, never from user text."""
    return f"d_{dataset_id.hex}"


def child_table_for(dataset_id: uuid.UUID, column: str) -> str:
    """Return the table name for a nested column's child table, built from a UUID."""
    return table_name_for(uuid.uuid5(uuid.NAMESPACE_URL, f"child|{dataset_id}|{column}"))


def write_sheets(
    db: Db, *, collection_id: str, document_id: str, sheets: Sequence[Sheet],
) -> list[str]:
    """Replace the document's dataset tables with the parsed sheets and return their names."""
    names: list[str] = []
    with db.transaction():
        _drop_document_tables(db, document_id)
        role = ensure_collection_role(db, collection_id)
        for sheet in sheets:
            if not sheet.columns:
                continue
            dataset_id = dataset_id_for(document_id, sheet.name)
            _write_main_table(db, dataset_id, collection_id, document_id, sheet, role)
            _write_child_tables(db, dataset_id, sheet, role)
            names.append(table_name_for(dataset_id))
    logger.info("datasets_written", document_id=document_id, tables=len(names))
    return names


def _drop_document_tables(db: Db, document_id: str) -> None:
    """Drop the tables from an earlier run of this document and forget their metadata."""
    rows = db.query(
        """
        SELECT c.table_name FROM dataset_child_tables c
        JOIN dataset_tables d ON d.id = c.dataset_id
        WHERE d.document_id = %s
        UNION ALL
        SELECT table_name FROM dataset_tables WHERE document_id = %s
        """,
        (document_id, document_id),
    )
    for row in rows:
        db.execute(sql.SQL("DROP TABLE IF EXISTS ds.{}").format(sql.Identifier(row["table_name"])))
    db.execute("DELETE FROM dataset_tables WHERE document_id = %s", (document_id,))


def _write_main_table(
    db: Db, dataset_id: uuid.UUID, collection_id: str, document_id: str,
    sheet: Sheet, role: str,
) -> None:
    """Create, record, fill, and grant the sheet's main table."""
    table_name = table_name_for(dataset_id)
    _create_table(db, table_name, sheet.columns, primary_key=True)
    _record_dataset(db, dataset_id, collection_id, document_id, sheet)
    rows = [(number, *row) for number, row in enumerate(sheet.rows, start=1)]
    _copy_rows(db, table_name, sheet.columns, rows)
    grant_table(db, table_name, role)


def _create_table(
    db: Db, table_name: str, columns: Sequence[ColumnSpec], primary_key: bool
) -> None:
    """Create a typed table: a source_row number plus one column per parsed column."""
    key = "source_row INTEGER NOT NULL"
    definitions = [sql.SQL(f"{key} PRIMARY KEY" if primary_key else key)]
    for column in columns:
        sql_type = SQL_TYPES.get(column.kind, SQL_TYPES[KIND_TEXT])
        definitions.append(sql.SQL("{} {}").format(sql.Identifier(column.name), sql.SQL(sql_type)))
    statement = sql.SQL("CREATE TABLE ds.{} ({})").format(
        sql.Identifier(table_name), sql.SQL(", ").join(definitions)
    )
    db.execute(statement)


def column_json(columns: Sequence[ColumnSpec]) -> list[dict[str, Any]]:
    """Describe columns for the metadata tables: name, header, type, blanks, short value list."""
    return [
        {"name": c.name, "label": c.label, "type": c.kind, "nulls": c.nulls, "values": c.values}
        for c in columns
    ]


def _record_dataset(
    db: Db, dataset_id: uuid.UUID, collection_id: str, document_id: str,
    sheet: Sheet,
) -> None:
    """Store the sheet's schema, row count, and warnings in dataset_tables."""
    db.execute(
        """
        INSERT INTO dataset_tables
            (id, collection_id, document_id, sheet_name, table_name, row_count, columns,
             warnings)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            dataset_id, collection_id, document_id, sheet.name, table_name_for(dataset_id),
            len(sheet.rows), Jsonb(column_json(sheet.columns)), Jsonb(sheet.warnings),
        ),
    )


def _copy_rows(
    db: Db, table_name: str, columns: Sequence[ColumnSpec],
    rows: Sequence[tuple[Any, ...]],
) -> None:
    """Bulk-load rows that start with their source_row, with COPY."""
    names = [ROW_KEY] + [column.name for column in columns]
    statement = sql.SQL("COPY ds.{} ({}) FROM STDIN").format(
        sql.Identifier(table_name), sql.SQL(", ").join(map(sql.Identifier, names))
    )
    db.copy_rows(statement, rows)


def _write_child_tables(
    db: Db, dataset_id: uuid.UUID, sheet: Sheet, role: str
) -> None:
    """Write one child table for each text column whose cells are lists or records."""
    for index, spec in enumerate(sheet.columns):
        if spec.kind != KIND_TEXT:
            continue
        child = nested_children(spec.name, [row[index] for row in sheet.rows])
        if child is not None:
            _write_child_table(db, dataset_id, child, role)


def _write_child_table(
    db: Db, dataset_id: uuid.UUID, child: ChildRows, role: str
) -> None:
    """Type the child's fields, then create, fill, index, record, and grant its table."""
    table_name = child_table_for(dataset_id, child.column)
    columns, rows = typed_child(child)
    _create_table(db, table_name, columns, primary_key=False)
    _copy_rows(db, table_name, columns, rows)
    db.execute(sql.SQL("CREATE INDEX ON ds.{} (source_row)").format(sql.Identifier(table_name)))
    db.execute(
        """
        INSERT INTO dataset_child_tables
            (table_name, dataset_id, column_name, shape, row_count, columns)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (
            table_name, dataset_id, child.column, child.shape, len(rows),
            Jsonb(column_json(columns)),
        ),
    )
    grant_table(db, table_name, role)


def typed_child(child: ChildRows) -> tuple[list[ColumnSpec], list[tuple[Any, ...]]]:
    """Type each child field like a sheet column and return the specs and the rows."""
    used_names = set(RESERVED_NAMES)
    specs: list[ColumnSpec] = []
    converted: list[list[Any]] = []
    for field_name in child.fields:
        cells = [cell_text(row.get(field_name)) for row in child.rows]
        spec, values = typed_column(field_name, cells, used_names)
        specs.append(spec)
        converted.append(values)
    rows = [
        (row[ROW_KEY], *(column[i] for column in converted)) for i, row in enumerate(child.rows)
    ]
    return specs, rows


# Entry point for the indexing job.

def index_tables(
    *, db: Db, data: bytes, suffix: str, collection_id: str, document_id: str,
    settings: Settings,
) -> list[str]:
    """Store every sheet of a tabular file as a typed table. Other file types are skipped."""
    if not is_tabular_suffix(suffix):
        return []
    sheets = parse_tabular(data, suffix, settings.max_dataset_rows, settings.max_dataset_columns)
    return write_sheets(db, collection_id=collection_id, document_id=document_id, sheets=sheets)
