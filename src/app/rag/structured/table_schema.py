"""Find the tables a table question may use and describe them for the SQL prompt.

The metadata (columns, types, short value lists, child tables) is read from dataset_tables and
dataset_child_tables with the app connection. Sample rows are read inside the collection
session (see access), so they come from the same tables the model's SQL can reach.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql

from app.rag.structured.flatten import ROW_KEY, child_name

TYPE_NAMES = {"numeric": "NUMERIC", "date": "DATE", "text": "TEXT"}
MAX_VALUE_CHARS = 40
SHAPE_NOTES = {
    "dict": "record with fields {fields}",
    "dict_list": "list of records with fields {fields}",
    "value_list": "list of values",
}


@dataclass(frozen=True)
class TableRef:
    """One table the SQL may name: its short name, stored table, columns, and parent.

    hidden lists main-table columns replaced by child tables; their raw text is not shown.
    """

    name: str
    table: str
    columns: list[dict[str, Any]]
    parent: str | None = None
    hidden: frozenset[str] = field(default_factory=frozenset)

    def shown_columns(self) -> list[dict[str, Any]]:
        """Return the columns shown to the model, without hidden nested-text columns."""
        return [column for column in self.columns if column["name"] not in self.hidden]


@dataclass(frozen=True)
class TableSet:
    """The tables for one question, main tables first, and the first main table's row count."""

    tables: list[TableRef]
    row_count: int

    def names(self) -> dict[str, str]:
        """Map each short name to its stored table, for the guard."""
        return {ref.name: ref.table for ref in self.tables}


def table_set(
    conn: psycopg.Connection, collection_id: UUID, tables: Sequence[tuple[str, str]]
) -> TableSet | None:
    """Return the named datasets of this collection with their child tables.

    tables lists (short name, stored table) pairs. Returns None when any is not in the
    collection, so a question can never reach another collection's table.
    """
    refs: list[TableRef] = []
    counts: list[int] = []
    for short_name, table_name in tables:
        found = _dataset_row(conn, collection_id, table_name)
        if found is None:
            return None
        dataset_id, row_count, columns = found
        children = _child_rows(conn, dataset_id)
        hidden = frozenset(column for column, *_ in children)
        refs.append(TableRef(short_name, table_name, columns, hidden=hidden))
        refs.extend(_child_ref(short_name, child) for child in children)
        counts.append(row_count)
    if not refs:
        return None
    return TableSet(tables=refs, row_count=counts[0])


def _dataset_row(
    conn: psycopg.Connection, collection_id: UUID, table_name: str
) -> tuple[UUID, int, list[dict[str, Any]]] | None:
    """Return the dataset's id, row count, and columns when it is in the collection."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, row_count, columns FROM dataset_tables
            WHERE collection_id = %s AND table_name = %s
            """,
            (collection_id, table_name),
        )
        row = cur.fetchone()
    return None if row is None else (row[0], int(row[1]), list(row[2]))


def _child_rows(conn: psycopg.Connection, dataset_id: UUID) -> list[tuple[Any, ...]]:
    """Return (column, table, columns, shape) for each child table of a dataset."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name, table_name, columns, shape FROM dataset_child_tables
            WHERE dataset_id = %s ORDER BY column_name
            """,
            (dataset_id,),
        )
        return list(cur.fetchall())


def _child_ref(main_name: str, child: tuple[Any, ...]) -> TableRef:
    """Build the reference of one child table, named after its column."""
    column, table, columns, _shape = child
    return TableRef(child_name(column, main_name), table, list(columns), parent=main_name)


def nested_column_notes(conn: psycopg.Connection, table_name: str) -> dict[str, str]:
    """Describe the list and record columns of a dataset by the fields inside them.

    Returns {column name: note}, for example {"items": "list of records with fields sku,
    qty"}, from the child-table metadata. Plain columns are left out.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.column_name, c.columns, c.shape FROM dataset_child_tables c
            JOIN dataset_tables d ON d.id = c.dataset_id
            WHERE d.table_name = %s ORDER BY c.column_name
            """,
            (table_name,),
        )
        rows = cur.fetchall()
    return {str(column): _shape_note(columns, shape) for column, columns, shape in rows}


def _shape_note(columns: list[dict[str, Any]], shape: str) -> str:
    """Write the note for one nested column from its child columns and shape."""
    fields = ", ".join(str(column["label"]) for column in columns)
    return SHAPE_NOTES.get(shape, "list of values").format(fields=fields)


def describe_tables(cur: psycopg.Cursor, tables: Sequence[TableRef], samples: int) -> str:
    """Describe each table for the prompt: columns, types, short value lists, sample rows."""
    return "\n\n".join(_describe_table(cur, ref, samples) for ref in tables)


def _describe_table(cur: psycopg.Cursor, ref: TableRef, samples: int) -> str:
    """Describe one table; a child table says how it joins to its parent."""
    columns = ref.shown_columns()
    lines = [f"  - {ROW_KEY} (INTEGER)", *(_column_line(column) for column in columns)]
    sample = "\n".join(f"  {_row_text(row)}" for row in _sample_rows(cur, ref, columns, samples))
    joins = "" if ref.parent is None else f" (join to {ref.parent} on {ROW_KEY})"
    return f"Table {ref.name}{joins}:\n" + "\n".join(lines) + f"\n  Sample rows:\n{sample}"


def _column_line(column: dict[str, Any]) -> str:
    """Describe one column; a text column with few distinct values lists them."""
    kind = TYPE_NAMES.get(str(column.get("type")), "TEXT")
    line = f"  - {column['name']} ({kind})"
    values = column.get("values") or []
    if not values:
        return line
    shown = ", ".join(repr(str(value)[:MAX_VALUE_CHARS]) for value in values)
    return f"{line} values: {shown}"


def _sample_rows(
    cur: psycopg.Cursor, ref: TableRef, columns: list[dict[str, Any]], samples: int
) -> list[tuple[Any, ...]]:
    """Read the first rows of the shown columns, each cell cut to a short length."""
    names = [sql.Identifier(ROW_KEY), *(sql.Identifier(c["name"]) for c in columns)]
    query = sql.SQL("SELECT {} FROM ds.{} ORDER BY {} LIMIT %s").format(
        sql.SQL(", ").join(names), sql.Identifier(ref.table), sql.Identifier(ROW_KEY)
    )
    cur.execute(query, (int(samples),))
    return [tuple(_short(cell) for cell in row) for row in cur.fetchall()]


def _row_text(row: tuple[Any, ...]) -> str:
    """Write a sample row: text quoted, numbers and dates plain, missing cells as NULL."""
    return "(" + ", ".join(_cell_text(cell) for cell in row) + ")"


def _cell_text(cell: Any) -> str:
    """Write one sample cell the way SQL would spell it."""
    if cell is None:
        return "NULL"
    return repr(cell) if isinstance(cell, str) else str(cell)


def _short(cell: Any) -> Any:
    """Cut long text cells, so uploaded text cannot fill the prompt."""
    if isinstance(cell, str) and len(cell) > MAX_VALUE_CHARS:
        return cell[:MAX_VALUE_CHARS] + "..."
    return cell
