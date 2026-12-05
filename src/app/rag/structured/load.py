"""Store parsed sheets as typed tables in the ds schema, replacing any earlier copy.

Each sheet becomes a main table. Each list or record column also becomes a child table joined on
source_row (see flatten), so model-written SQL can query nested cells. Every table is readable
only by its collection's role (see access).
"""

import uuid
from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.observability import get_logger
from app.rag.structured.access import ensure_collection_role, grant_table
from app.rag.structured.flatten import ROW_KEY, ChildRows, cell_text, nested_children
from app.rag.structured.parse import (
    KIND_DATE,
    KIND_NUMERIC,
    KIND_TEXT,
    RESERVED_NAMES,
    ColumnSpec,
    Sheet,
    typed_column,
)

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
    conn: psycopg.Connection,
    *,
    collection_id: str,
    document_id: str,
    sheets: Sequence[Sheet],
) -> list[str]:
    """Replace the document's dataset tables with the parsed sheets and return their names."""
    names: list[str] = []
    with conn.transaction():
        _drop_document_tables(conn, document_id)
        role = ensure_collection_role(conn, collection_id)
        for sheet in sheets:
            if not sheet.columns:
                continue
            dataset_id = dataset_id_for(document_id, sheet.name)
            _write_main_table(conn, dataset_id, collection_id, document_id, sheet, role)
            _write_child_tables(conn, dataset_id, sheet, role)
            names.append(table_name_for(dataset_id))
    logger.info("datasets_written", document_id=document_id, tables=len(names))
    return names


def _drop_document_tables(conn: psycopg.Connection, document_id: str) -> None:
    """Drop the tables from an earlier run of this document and forget their metadata."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.table_name FROM dataset_child_tables c
            JOIN dataset_tables d ON d.id = c.dataset_id
            WHERE d.document_id = %s
            UNION ALL
            SELECT table_name FROM dataset_tables WHERE document_id = %s
            """,
            (document_id, document_id),
        )
        for (table_name,) in cur.fetchall():
            cur.execute(sql.SQL("DROP TABLE IF EXISTS ds.{}").format(sql.Identifier(table_name)))
        cur.execute("DELETE FROM dataset_tables WHERE document_id = %s", (document_id,))


def _write_main_table(
    conn: psycopg.Connection,
    dataset_id: uuid.UUID,
    collection_id: str,
    document_id: str,
    sheet: Sheet,
    role: str,
) -> None:
    """Create, record, fill, and grant the sheet's main table."""
    table_name = table_name_for(dataset_id)
    _create_table(conn, table_name, sheet.columns, primary_key=True)
    _record_dataset(conn, dataset_id, collection_id, document_id, sheet)
    rows = [(number, *row) for number, row in enumerate(sheet.rows, start=1)]
    _copy_rows(conn, table_name, sheet.columns, rows)
    grant_table(conn, table_name, role)


def _create_table(
    conn: psycopg.Connection, table_name: str, columns: Sequence[ColumnSpec], primary_key: bool
) -> None:
    """Create a typed table: a source_row number plus one column per parsed column."""
    key = "source_row INTEGER NOT NULL"
    definitions = [sql.SQL(f"{key} PRIMARY KEY" if primary_key else key)]
    for column in columns:
        sql_type = SQL_TYPES.get(column.kind, SQL_TYPES[KIND_TEXT])
        definitions.append(
            sql.SQL("{} {}").format(sql.Identifier(column.name), sql.SQL(sql_type))
        )
    statement = sql.SQL("CREATE TABLE ds.{} ({})").format(
        sql.Identifier(table_name), sql.SQL(", ").join(definitions)
    )
    with conn.cursor() as cur:
        cur.execute(statement)


def column_json(columns: Sequence[ColumnSpec]) -> list[dict[str, Any]]:
    """Describe columns for the metadata tables: name, header, type, blanks, short value list."""
    return [
        {"name": c.name, "label": c.label, "type": c.kind, "nulls": c.nulls, "values": c.values}
        for c in columns
    ]


def _record_dataset(
    conn: psycopg.Connection,
    dataset_id: uuid.UUID,
    collection_id: str,
    document_id: str,
    sheet: Sheet,
) -> None:
    """Store the sheet's schema, row count, and warnings in dataset_tables."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO dataset_tables
                (id, collection_id, document_id, sheet_name, table_name, row_count, columns,
                 warnings)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                dataset_id,
                collection_id,
                document_id,
                sheet.name,
                table_name_for(dataset_id),
                len(sheet.rows),
                Jsonb(column_json(sheet.columns)),
                Jsonb(sheet.warnings),
            ),
        )


def _copy_rows(
    conn: psycopg.Connection,
    table_name: str,
    columns: Sequence[ColumnSpec],
    rows: Sequence[tuple[Any, ...]],
) -> None:
    """Bulk-load rows that start with their source_row, with COPY."""
    names = [ROW_KEY] + [column.name for column in columns]
    statement = sql.SQL("COPY ds.{} ({}) FROM STDIN").format(
        sql.Identifier(table_name), sql.SQL(", ").join(map(sql.Identifier, names))
    )
    with conn.cursor() as cur, cur.copy(statement) as copy:
        for row in rows:
            copy.write_row(row)


def _write_child_tables(
    conn: psycopg.Connection, dataset_id: uuid.UUID, sheet: Sheet, role: str
) -> None:
    """Write one child table for each text column whose cells are lists or records."""
    for index, spec in enumerate(sheet.columns):
        if spec.kind != KIND_TEXT:
            continue
        child = nested_children(spec.name, [row[index] for row in sheet.rows])
        if child is not None:
            _write_child_table(conn, dataset_id, child, role)


def _write_child_table(
    conn: psycopg.Connection, dataset_id: uuid.UUID, child: ChildRows, role: str
) -> None:
    """Type the child's fields, then create, fill, index, record, and grant its table."""
    table_name = child_table_for(dataset_id, child.column)
    columns, rows = typed_child(child)
    _create_table(conn, table_name, columns, primary_key=False)
    _copy_rows(conn, table_name, columns, rows)
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("CREATE INDEX ON ds.{} (source_row)").format(sql.Identifier(table_name))
        )
        cur.execute(
            """
            INSERT INTO dataset_child_tables
                (table_name, dataset_id, column_name, shape, row_count, columns)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                table_name,
                dataset_id,
                child.column,
                child.shape,
                len(rows),
                Jsonb(column_json(columns)),
            ),
        )
    grant_table(conn, table_name, role)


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
        (row[ROW_KEY], *(column[i] for column in converted))
        for i, row in enumerate(child.rows)
    ]
    return specs, rows
