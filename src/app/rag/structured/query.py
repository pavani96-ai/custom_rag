"""Answer questions about stored datasets with model-written SQL on PostgreSQL.

The tables are found through dataset_tables for this collection only. The SQL runs through the
rag_readonly role, switched to the collection's role for one read-only transaction (access), so
it can reach only this collection's tables, and it is checked by the guard (sql_guard) first.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from app.config.settings import Settings
from app.db.database import Db, connect_db
from app.observability.tracing import timed_stage
from app.rag.structured.flatten import MAIN_TABLE
from app.rag.structured.sql_query import (
    NOT_FOUND_MARKER,
    TABLE_ANSWER_LEAD,
    DatasetAnswer,
    ask_dataset_sql,
    table_answer,
)
from app.rag.structured.table_schema import TableSet, nested_column_notes, table_set

__all__ = [
    "NOT_FOUND_MARKER", "TABLE_ANSWER_LEAD", "DatasetAnswer", "answer_from_dataset",
    "answer_from_datasets", "nested_column_notes", "readonly_db", "table_answer",
]


@contextmanager
def readonly_db(settings: Settings) -> Iterator[Db]:
    """Open a read-only rag_readonly connection limited to TABLE_SQL_TIMEOUT_MS per statement."""
    timeout = int(settings.table_sql_timeout_ms)
    options = f"-c default_transaction_read_only=on -c statement_timeout={timeout}"
    with connect_db(settings.readonly_database_url, options=options) as db:
        yield db


def answer_from_dataset(
    *, settings: Settings, llm: Any, app_db: Db, collection_id: UUID, table_name: str,
    question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer a question about one dataset in a collection. Return None if it is not there.

    params are values from earlier steps, bound as $name parameters in the generated SQL.
    """
    with timed_stage("table_lookup"):
        tables = table_set(app_db, collection_id, [(MAIN_TABLE, table_name)])
    if tables is None:
        return None
    return _ask(settings, llm, collection_id, tables, question, params)


def answer_from_datasets(
    *, settings: Settings, llm: Any, app_db: Db, collection_id: UUID,
    tables: list[tuple[str, str]], question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer one question that joins several datasets. Return None if any is not there.

    tables lists (name in the SQL, internal table name) pairs; the first is the main table.
    """
    with timed_stage("table_lookup"):
        found = table_set(app_db, collection_id, tables)
    if found is None:
        return None
    return _ask(settings, llm, collection_id, found, question, params)


def _ask(
    settings: Settings, llm: Any, collection_id: UUID, tables: TableSet, question: str,
    params: dict[str, Any] | None,
) -> DatasetAnswer | None:
    """Open a read-only connection and let the model's SQL answer from the tables."""
    with readonly_db(settings) as readonly:
        return ask_dataset_sql(
            settings=settings, llm=llm, db=readonly, collection_id=collection_id,
            tables=tables, question=question, params=params,
        )
