"""Collect the table queries a request ran, for callers that ask to see them (evals).

`capture_sql()` starts an empty list for the current context; `record_query` appends to it.
Outside `capture_sql()` nothing is kept. The multistep executor runs steps in copies of the
caller's context, so every step appends to the same list.
"""

import datetime
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from typing import Any

from app.schema.models import ExecutedQuery

_queries: ContextVar[list[ExecutedQuery] | None] = ContextVar("sql_capture", default=None)


@contextmanager
def capture_sql() -> Iterator[list[ExecutedQuery]]:
    """Keep the queries run inside this block in the yielded list."""
    queries: list[ExecutedQuery] = []
    token = _queries.set(queries)
    try:
        yield queries
    finally:
        _queries.reset(token)


def record_query(sql: str, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
    """Keep one query that ran and its result rows, when capture is on."""
    queries = _queries.get()
    if queries is None:
        return
    plain_rows = [[json_value(cell) for cell in row] for row in rows]
    queries.append(ExecutedQuery(sql=sql, columns=columns, rows=plain_rows))


def json_value(value: Any) -> Any:
    """Return a cell as a JSON-safe value: numbers as floats, dates as ISO text."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return str(value)
