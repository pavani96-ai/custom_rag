"""Store parsed sheets as typed tables in the ds schema, replacing any earlier copy."""

import uuid
from collections.abc import Sequence

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.observability import get_logger
from app.rag.structured.parse import KIND_DATE, KIND_NUMERIC, Sheet

logger = get_logger(__name__)

SQL_TYPES = {KIND_NUMERIC: "NUMERIC", KIND_DATE: "DATE", "text": "TEXT"}


def dataset_id_for(document_id: str, sheet_name: str) -> uuid.UUID:
    """Derive a stable ID per document sheet, so a retry replaces the same table."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"dataset|{document_id}|{sheet_name}")


def table_name_for(dataset_id: uuid.UUID) -> str:
    """Return the table name for a dataset. It is built from a UUID, never from user text."""
    return f"d_{dataset_id.hex}"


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
        for sheet in sheets:
            if not sheet.columns:
                continue
            dataset_id = dataset_id_for(document_id, sheet.name)
            _create_table(conn, dataset_id, sheet)
            _record_dataset(conn, dataset_id, collection_id, document_id, sheet)
            _copy_rows(conn, table_name_for(dataset_id), sheet)
            names.append(table_name_for(dataset_id))
    logger.info("datasets_written", document_id=document_id, tables=len(names))
    return names


def _drop_document_tables(conn: psycopg.Connection, document_id: str) -> None:
    """Drop the tables from an earlier run of this document and forget their metadata."""
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM dataset_tables WHERE document_id = %s", (document_id,))
        for (table_name,) in cur.fetchall():
            cur.execute(sql.SQL("DROP TABLE IF EXISTS ds.{}").format(sql.Identifier(table_name)))
        cur.execute("DELETE FROM dataset_tables WHERE document_id = %s", (document_id,))


def _create_table(conn: psycopg.Connection, dataset_id: uuid.UUID, sheet: Sheet) -> None:
    """Create the typed table: a source_row number plus one column per parsed column."""
    definitions = [sql.SQL("source_row INTEGER NOT NULL PRIMARY KEY")]
    for column in sheet.columns:
        sql_type = SQL_TYPES.get(column.kind, SQL_TYPES["text"])
        definitions.append(
            sql.SQL("{} {}").format(sql.Identifier(column.name), sql.SQL(sql_type))
        )
    statement = sql.SQL("CREATE TABLE ds.{} ({})").format(
        sql.Identifier(table_name_for(dataset_id)), sql.SQL(", ").join(definitions)
    )
    with conn.cursor() as cur:
        cur.execute(statement)


def _record_dataset(
    conn: psycopg.Connection,
    dataset_id: uuid.UUID,
    collection_id: str,
    document_id: str,
    sheet: Sheet,
) -> None:
    """Store the sheet's schema, row count, and warnings in dataset_tables."""
    columns = [
        {"name": c.name, "label": c.label, "type": c.kind, "nulls": c.nulls} for c in sheet.columns
    ]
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
                Jsonb(columns),
                Jsonb(sheet.warnings),
            ),
        )


def _copy_rows(conn: psycopg.Connection, table_name: str, sheet: Sheet) -> None:
    """Bulk-load the rows with COPY, numbering them from 1 in sheet order."""
    names = ["source_row"] + [column.name for column in sheet.columns]
    statement = sql.SQL("COPY ds.{} ({}) FROM STDIN").format(
        sql.Identifier(table_name), sql.SQL(", ").join(map(sql.Identifier, names))
    )
    with conn.cursor() as cur, cur.copy(statement) as copy:
        for number, row in enumerate(sheet.rows, start=1):
            copy.write_row((number, *row))
