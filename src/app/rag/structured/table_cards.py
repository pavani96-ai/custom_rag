"""Table cards: the search texts that describe a stored table file, without its rows.

Runs in the Celery worker (sync `Db`) when a table file is indexed. A card holds the file,
sheet and row count, the columns with types and short value lists, a few sample rows, and the
distinct values of varied text columns; document search indexes it in place of the rows (owner,
2026-12-07). The description text is the one table questions use (table_query.describe_text).
"""

from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

from psycopg import sql

from app.db.database import Db
from app.rag.structured import table_query
from app.rag.structured.table_ingest import safe_name

CARD_SAMPLE_ROWS = 3


def _describe_table(db: Db, ref: table_query.TableRef, samples: int) -> str:
    """Describe one table the way the SQL prompt does, reading its sample rows."""
    columns = ref.shown_columns()
    rows = db.query_table(
        table_query.sample_query(ref, columns), (int(samples),), int(samples)
    ).rows
    return table_query.describe_text(
        ref, columns, [tuple(table_query.short_cell(cell) for cell in row) for row in rows]
    )


@dataclass(frozen=True)
class TableCard:
    """The search texts of one stored sheet: its description, then its key values in pieces."""

    sheet: str
    texts: list[str]


def table_cards(
    db: Db, document_id: str, filename: str, max_values: int, max_chars: int,
) -> list[TableCard]:
    """Describe each stored sheet of a table file for document search, without its rows.

    A card holds the file, sheet and row count, the columns with types and short value lists,
    a few sample rows, and the distinct values of text columns too varied to list (up to
    max_values each), so search can find which table holds an entity. Texts are cut to
    max_chars. The table is named after its file, never by its stored name.
    """
    sheets = db.query(
        """
        SELECT id, sheet_name, table_name, row_count, columns FROM dataset_tables
        WHERE document_id = %s ORDER BY sheet_name
        """,
        (document_id,),
    )
    return [_table_card(db, sheet, filename, max_values, max_chars) for sheet in sheets]


def _table_card(
    db: Db, sheet: dict[str, Any], filename: str, max_values: int, max_chars: int
) -> TableCard:
    """Build the card of one stored sheet from its dataset_tables row."""
    hidden = table_query.hidden_columns(db.query(table_query.CHILD_ROWS_SQL, (sheet["id"],)))
    name = safe_name(PurePath(filename).stem)
    ref = table_query.TableRef(name, sheet["table_name"], list(sheet["columns"]), hidden=hidden)
    header = f"Table file {filename}, sheet {sheet['sheet_name']}: {sheet['row_count']} rows."
    texts = _card_texts(db, ref, header, max_values, max_chars)
    return TableCard(sheet["sheet_name"], texts)


def _card_texts(
    db: Db, ref: table_query.TableRef, header: str, max_values: int, max_chars: int,
) -> list[str]:
    """Write one sheet's description texts, then one run of texts per key column's values."""
    lines = _describe_table(db, ref, CARD_SAMPLE_ROWS).splitlines()
    texts = _packed(header, lines, "\n", max_chars)
    for column in _key_columns(ref):
        values = _key_values(db, ref.table, column["name"], max_values)
        prefix = f"{header} Values of {column['label']}:"
        texts.extend(_packed(prefix, values, ", ", max_chars))
    return texts


def _key_columns(ref: table_query.TableRef) -> list[dict[str, Any]]:
    """Return the text columns with too many distinct values to be listed in the description."""
    return [
        column for column in ref.shown_columns()
        if column.get("type") == "text" and not column.get("values")
    ]


def _key_values(db: Db, table: str, column: str, limit: int) -> list[str]:
    """Read up to limit distinct, non-empty values of one text column, in order."""
    query = sql.SQL(
        "SELECT DISTINCT {col} FROM ds.{table} WHERE {col} IS NOT NULL AND {col} <> '' "
        "ORDER BY 1 LIMIT %s"
    ).format(col=sql.Identifier(column), table=sql.Identifier(table))
    rows = db.query_table(query, (int(limit),), int(limit)).rows
    return [str(table_query.short_cell(row[0])) for row in rows]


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
