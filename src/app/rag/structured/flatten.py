"""Turn nested cells of a parsed sheet into child tables, once, at ingest.

Models write flat SQL far more reliably than SQL over nested values, so list and record cells
are stored a second time as child tables joined to the main table on source_row:
- a list of records becomes one child row per record, one column per (flattened) field
- a list of plain values becomes one child row per value, in a column named value
- a record (dict) becomes one child row, one column per (flattened) field
The main table keeps the original cell text, so existing readers still work.
"""

import ast
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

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
