"""Answer questions about a stored dataset with LlamaIndex's PandasQueryEngine.

The engine runs model-written Python in this process, as the project owner chose. The data is
read through the rag_readonly role, which can only SELECT, so the query cannot change the tables.
"""

import contextlib
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pandas as pd
import psycopg
from llama_index.experimental import exec_utils
from llama_index.experimental.query_engine import PandasQueryEngine
from psycopg import sql

from app.config.settings import Settings
from app.observability import get_logger

logger = get_logger(__name__)
_SIGNAL_TIME_LIMIT = exec_utils._time_limit


@contextlib.contextmanager
def _time_limit_if_main_thread(seconds: int) -> Iterator[None]:
    """Apply LlamaIndex's signal time limit only on the main thread.

    Temporary quick patch: signal.signal() fails on worker threads, which is where FastAPI runs
    this code. Off the main thread the code runs with no time limit. See CLAUDE.md.
    """
    if threading.current_thread() is threading.main_thread():
        with _SIGNAL_TIME_LIMIT(seconds):
            yield
    else:
        yield


exec_utils._time_limit = _time_limit_if_main_thread

NOT_FOUND_MARKER = "NOT_FOUND"
INSTRUCTION_STR = (
    "Write Python that answers the question using the DataFrame df. Numeric columns hold "
    "decimal.Decimal values. Do not read or write files, use the network, or print. End with "
    "the value that answers the question. Use only the columns that exist in df. If the "
    f"question needs a column or record that is not in df, or no row matches, end with the "
    f"text {NOT_FOUND_MARKER} and nothing else. Never guess a value."
)
STATEMENT_TIMEOUT_MS = 15000


@dataclass(frozen=True)
class DatasetAnswer:
    """The answer text, the Python the model wrote, and how many rows it saw."""

    answer: str
    code: str
    row_count: int


def readonly_connection(settings: Settings) -> psycopg.Connection:
    """Open a read-only connection with a statement timeout. Use it as a context manager."""
    return psycopg.connect(
        settings.readonly_database_url,
        autocommit=True,
        options=f"-c default_transaction_read_only=on -c statement_timeout={STATEMENT_TIMEOUT_MS}",
    )


def dataset_table_for(conn: psycopg.Connection, collection_id: UUID, table_name: str) -> int | None:
    """Return the row count of a dataset table in this collection, or None when it is absent."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT row_count FROM dataset_tables WHERE collection_id = %s AND table_name = %s",
            (collection_id, table_name),
        )
        row = cur.fetchone()
    return None if row is None else int(row[0])


def load_frame(conn: psycopg.Connection, table_name: str) -> pd.DataFrame:
    """Read every row of a dataset table into a DataFrame in sheet order."""
    query = sql.SQL("SELECT * FROM ds.{} ORDER BY source_row").format(sql.Identifier(table_name))
    with conn.cursor() as cur:
        cur.execute(query)
        names = [column.name for column in cur.description or []]
        return pd.DataFrame(cur.fetchall(), columns=names)


def ask_dataset(
    *, llm: Any, frame: pd.DataFrame, question: str, row_count: int
) -> DatasetAnswer | None:
    """Run the question through PandasQueryEngine and log the code it wrote.

    Return None when the model says the table lacks the column or record the question needs.
    """
    engine = PandasQueryEngine(
        df=frame,
        llm=llm,
        instruction_str=INSTRUCTION_STR,
        synthesize_response=True,
    )
    started = time.perf_counter()
    response = engine.query(question)
    code = str(response.metadata.get("pandas_instruction_str", ""))
    logger.info(
        "structured_query",
        question=question,
        code=code,
        rows=row_count,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    if NOT_FOUND_MARKER in str(response):
        logger.info("structured_query_not_found", question=question, rows=row_count)
        return None
    return DatasetAnswer(answer=str(response), code=code, row_count=row_count)


def answer_from_dataset(
    *,
    settings: Settings,
    llm: Any,
    app_conn: psycopg.Connection,
    collection_id: UUID,
    table_name: str,
    question: str,
) -> DatasetAnswer | None:
    """Answer a question about one dataset in a collection. Return None if it is not there."""
    row_count = dataset_table_for(app_conn, collection_id, table_name)
    if row_count is None:
        return None
    with readonly_connection(settings) as readonly:
        frame = load_frame(readonly, table_name)
    return ask_dataset(llm=llm, frame=frame, question=question, row_count=row_count)
