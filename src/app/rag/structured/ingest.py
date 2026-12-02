"""Entry point for the indexing job: store a tabular upload as typed datasets."""

import psycopg

from app.config.settings import Settings
from app.rag.structured.load import write_sheets
from app.rag.structured.parse import is_tabular_suffix, parse_tabular


def index_tables(
    *,
    conn: psycopg.Connection,
    data: bytes,
    suffix: str,
    collection_id: str,
    document_id: str,
    settings: Settings,
) -> list[str]:
    """Store every sheet of a tabular file as a typed table. Other file types are skipped."""
    if not is_tabular_suffix(suffix):
        return []
    sheets = parse_tabular(
        data, suffix, settings.max_dataset_rows, settings.max_dataset_columns
    )
    return write_sheets(
        conn, collection_id=collection_id, document_id=document_id, sheets=sheets
    )
