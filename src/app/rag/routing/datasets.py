"""List the structured sheets in a collection for the question router."""

from uuid import UUID

import psycopg

from app.schema.models import DatasetSummary


def list_datasets(conn: psycopg.Connection, collection_id: UUID) -> list[DatasetSummary]:
    """Return every stored sheet in the collection, ordered by file and sheet name."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT dt.table_name, dt.sheet_name, d.filename, dt.columns
            FROM dataset_tables dt
            JOIN documents d ON d.id = dt.document_id
            WHERE dt.collection_id = %s AND d.status = 'ready'
            ORDER BY d.filename, dt.sheet_name
            """,
            (collection_id,),
        )
        rows = cur.fetchall()
    return [
        DatasetSummary(
            table_name=table_name,
            sheet_name=sheet_name,
            filename=filename,
            columns=[column["label"] for column in columns],
        )
        for table_name, sheet_name, filename, columns in rows
    ]
