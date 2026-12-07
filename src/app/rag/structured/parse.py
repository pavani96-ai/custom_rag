"""Parse tabular uploads (CSV, XLSX, XLS, JSON) into typed sheets and collect import warnings."""

import io
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath
from typing import Any

import pandas as pd

from app.exception_handling.exceptions import DatasetLimitError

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
