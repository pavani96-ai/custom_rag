"""Find the tables a table question may use, describe them for the SQL prompt, and write the
table cards that document search indexes instead of a table file's rows.

The metadata (columns, types, short value lists, child tables) is read from dataset_tables and
dataset_child_tables with the app connection. Sample rows are read inside the collection
session (see access), so they come from the same tables the model's SQL can reach.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql

from app.rag.structured.flatten import ROW_KEY, child_name, safe_name

TYPE_NAMES = {"numeric": "NUMERIC", "date": "DATE", "text": "TEXT"}
MAX_VALUE_CHARS = 40
CARD_SAMPLE_ROWS = 3
SHAPE_NOTES = {
    "dict": "record with fields {fields}", "dict_list": "list of records with fields {fields}",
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


@dataclass(frozen=True)
class TableCard:
    """The search texts of one stored sheet: its description, then its key values in pieces."""

    sheet: str
    texts: list[str]


def table_cards(
    conn: psycopg.Connection, document_id: str, filename: str, max_values: int, max_chars: int,
) -> list[TableCard]:
    """Describe each stored sheet of a table file for document search, without its rows.

    A card holds the file, sheet and row count, the columns with types and short value lists,
    a few sample rows, and the distinct values of text columns too varied to list (up to
    max_values each), so search can find which table holds an entity. Texts are cut to
    max_chars. The table is named after its file, never by its stored name.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, sheet_name, table_name, row_count, columns FROM dataset_tables
            WHERE document_id = %s ORDER BY sheet_name
            """,
            (document_id,),
        )
        sheets = cur.fetchall()
    cards = []
    for dataset_id, sheet, table, row_count, columns in sheets:
        hidden = frozenset(column for column, *_ in _child_rows(conn, dataset_id))
        ref = TableRef(safe_name(PurePath(filename).stem), table, list(columns), hidden=hidden)
        header = f"Table file {filename}, sheet {sheet}: {row_count} rows."
        cards.append(TableCard(sheet, _card_texts(conn, ref, header, max_values, max_chars)))
    return cards


def _card_texts(
    conn: psycopg.Connection, ref: TableRef, header: str, max_values: int, max_chars: int,
) -> list[str]:
    """Write one sheet's description texts, then one run of texts per key column's values."""
    with conn.cursor() as cur:
        lines = _describe_table(cur, ref, CARD_SAMPLE_ROWS).splitlines()
        texts = _packed(header, lines, "\n", max_chars)
        for column in _key_columns(ref):
            values = _key_values(cur, ref.table, column["name"], max_values)
            prefix = f"{header} Values of {column['label']}:"
            texts.extend(_packed(prefix, values, ", ", max_chars))
    return texts


def _key_columns(ref: TableRef) -> list[dict[str, Any]]:
    """Return the text columns with too many distinct values to be listed in the description."""
    return [
        column for column in ref.shown_columns()
        if column.get("type") == "text" and not column.get("values")
    ]


def _key_values(cur: psycopg.Cursor, table: str, column: str, limit: int) -> list[str]:
    """Read up to limit distinct, non-empty values of one text column, in order."""
    query = sql.SQL(
        "SELECT DISTINCT {col} FROM ds.{table} WHERE {col} IS NOT NULL AND {col} <> '' "
        "ORDER BY 1 LIMIT %s"
    ).format(col=sql.Identifier(column), table=sql.Identifier(table))
    cur.execute(query, (int(limit),))
    return [str(_short(row[0])) for row in cur.fetchall()]


def _packed(prefix: str, pieces: list[str], separator: str, max_chars: int) -> list[str]:
    """Join pieces into texts that each start with prefix and stay within max_chars.

    A piece longer than the room left is a text of its own, so nothing is dropped.
    """
    texts: list[str] = []
    current: list[str] = []
    room = max_chars - len(prefix) - 1
    size = 0
    for piece in pieces:
        if current and size + len(piece) + len(separator) > room:
            texts.append(prefix + "\n" + separator.join(current))
            current, size = [], 0
        current.append(piece)
        size += len(piece) + len(separator)
    if current:
        texts.append(prefix + "\n" + separator.join(current))
    return texts
