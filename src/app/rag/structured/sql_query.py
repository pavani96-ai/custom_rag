"""Answer a question from datasets: the model writes one PostgreSQL SELECT, and we run it.

The SQL goes through the guard (sql_guard), then runs inside the collection session (access):
a read-only transaction under the collection's role, with time and memory limits. Values from
earlier plan steps are bound parameters, never text in the SQL. When the SQL is refused or
fails, the SQL and the error go back to the model, up to the retry limit.
"""

import datetime
import re
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg
from llama_index.core import PromptTemplate

from app.config.settings import Settings
from app.db.dataset_access import collection_session
from app.exception_handling.exceptions import UnsafeQueryError
from app.guardrails.untrusted import user_question
from app.observability import get_logger
from app.observability.langfuse_tracing import record_step
from app.observability.llm_usage import llm_stage
from app.observability.sql_capture import json_value, record_query
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import NOT_FOUND_MARKER, PARAMS_RULE, RETRY_NOTE, SQL_PROMPT
from app.rag.structured.flatten import safe_name
from app.rag.structured.sql_guard import guard
from app.rag.structured.table_schema import TableSet, describe_tables

logger = get_logger(__name__)

# Table answers are the computed value under this lead. No second model call writes a sentence.
TABLE_ANSWER_LEAD = "Computed from the table:"
FENCE_PATTERN = re.compile(r"```(?:sql|postgres|postgresql)?\s*(.*?)```", re.DOTALL | re.I)


@dataclass(frozen=True)
class DatasetAnswer:
    """The answer text, the SQL the model wrote, how many rows the table has, and the value.

    value is the raw result, so a later step can use it as a parameter: a single value, a list
    of values for one column, a dict for one row, or a list of dicts for several rows.
    """

    answer: str
    code: str
    row_count: int
    value: Any = None


@dataclass(frozen=True)
class QueryResult:
    """Column names and rows of a finished SELECT, and whether the row cap cut it short."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool


def bind_params(params: dict[str, Any]) -> dict[str, Any]:
    """Flatten step values into SQL parameters.

    A record becomes one parameter per field ($rec_region). Several records become one list
    per field ($rows_sku). Other values keep their name.
    """
    bound: dict[str, Any] = {}
    for name, value in params.items():
        if isinstance(value, dict):
            bound.update({f"{name}_{safe_name(k)}": v for k, v in value.items()})
        elif _is_record_list(value):
            bound.update(_field_lists(name, value))
        else:
            bound[name] = value
    return bound


def _is_record_list(value: Any) -> bool:
    """True for a non-empty list whose items are all records."""
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _field_lists(name: str, records: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Turn several records into one list parameter per field."""
    keys = list(dict.fromkeys(key for record in records for key in record))
    return {f"{name}_{safe_name(key)}": [record.get(key) for record in records] for key in keys}


def params_text(params: dict[str, Any]) -> str:
    """Describe the parameters for the prompt, or nothing when there are none."""
    if not params:
        return ""
    names = ", ".join(_param_line(name, value) for name, value in params.items())
    return PARAMS_RULE.format(names=names)


def _param_line(name: str, value: Any) -> str:
    """Describe one parameter. Records list the per-field parameters to use instead."""
    if isinstance(value, dict) and value:
        fields = ", ".join(f"${name}_{safe_name(key)}" for key in value)
        return f"${name} (a record; use its fields as {fields})"
    if _is_record_list(value):
        fields = ", ".join(f"${key}" for key in _field_lists(name, value))
        return f"${name} (several records; use each field as a list: {fields})"
    return f"${name} ({kind_of(value)})"


def kind_of(value: Any) -> str:
    """Name the kind of a parameter value for the prompt."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float, Decimal)):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "record"
    return "text"


def sql_from_reply(reply: str) -> str:
    """Return the SQL inside a code fence, or the whole reply when it has none."""
    match = FENCE_PATTERN.search(reply)
    return (match.group(1) if match else reply).strip()


def result_value(result: QueryResult) -> Any:
    """Shape the rows: one value, a list for one column, a dict for one row, or a list of dicts."""
    if len(result.columns) == 1:
        values = [row[0] for row in result.rows]
        return values[0] if len(values) == 1 else values
    records = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    return records[0] if len(records) == 1 else records


def format_value(value: Any) -> str:
    """Write one cell for the answer. Numbers get at most 4 decimals and no exponent."""
    if isinstance(value, float) and value == value and abs(value) < 1e15:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, Decimal) and value.is_finite():
        return _decimal_text(value)
    if isinstance(value, datetime.datetime) and value.time() == datetime.time(0):
        return value.date().isoformat()
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return str(value)


def _decimal_text(value: Decimal) -> str:
    """Write a decimal with at most 4 decimals, no exponent, and no trailing zeros."""
    exponent = value.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -4:
        value = value.quantize(Decimal("0.0001"))
    text = f"{value:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_result(result: QueryResult) -> str:
    """Write the result as text: a value, one value per line, or `column: value` lines."""
    if len(result.columns) == 1:
        lines = [format_value(row[0]) for row in result.rows]
    else:
        lines = [_row_text(result.columns, row) for row in result.rows]
    if result.truncated:
        lines.append(f"(showing the first {len(result.rows)} rows)")
    return "\n".join(lines)


def _row_text(columns: list[str], row: tuple[Any, ...]) -> str:
    """Write one result row as `column: value` pairs."""
    return "; ".join(
        f"{name}: {format_value(cell)}" for name, cell in zip(columns, row, strict=True)
    )


def table_answer(value: str) -> str:
    """Present the computed value under a fixed lead line."""
    return f"{TABLE_ANSWER_LEAD}\n\n{value.strip()}"


def ask_dataset_sql(
    *, settings: Settings, llm: Any, conn: psycopg.Connection, collection_id: UUID,
    tables: TableSet, question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer from the tables with one model-written SELECT, retrying failed SQL with its error.

    conn is a rag_readonly connection. Everything runs in one collection session, so the SQL
    can read only this collection's tables. Return None when the model says the tables lack the
    data, when the query returns no rows, or when every attempt fails. One model call per
    attempt; no call writes a sentence.
    """
    params = params or {}
    bound = bind_params(params)
    with collection_session(conn, collection_id, settings.table_sql_timeout_ms) as cur:
        with timed_stage("table_describe"):
            schema = describe_tables(cur, tables.tables, settings.table_sample_rows)
        note = ""
        for attempt in range(settings.table_query_retries + 1):
            code = _write_sql(llm, schema, question, params, note, tables.row_count, attempt)
            if code.startswith(NOT_FOUND_MARKER):
                logger.info("structured_query_not_found", question=question, rows=tables.row_count)
                return None
            try:
                result = run_select(
                    conn, cur, code, tables.names(), bound, settings.table_max_result_rows
                )
            except (psycopg.Error, UnsafeQueryError) as error:
                _log_failure(question, code, error, attempt, params, tables.row_count)
                note = RETRY_NOTE.format(code=code, error=_error_text(error))
                continue
            record_query(code, result.columns, result.rows)
            return _finished(result, code, question, tables.row_count)
    return None


def run_select(
    conn: psycopg.Connection, cur: psycopg.Cursor, code: str, names: dict[str, str],
    bound: dict[str, Any], max_rows: int,
) -> QueryResult:
    """Guard the SQL, then run it in a savepoint so a failure leaves the session usable.

    Keeps at most max_rows rows (TABLE_MAX_RESULT_ROWS) and marks the result truncated past it.
    """
    guarded = guard(code, names, bound)
    values = {name: bound[name] for name in guarded.params}
    with timed_stage("table_sql_run"), conn.transaction():
        parameters = {name: json_value(value) for name, value in values.items()}
        record_step(input=code, metadata={"parameters": parameters})
        cur.execute(guarded.sql, values)
        rows = cur.fetchmany(max_rows + 1)
        columns = [column.name for column in cur.description or []]
        truncated = len(rows) > max_rows
        record_step(output=_result_view(columns, rows[:max_rows], truncated))
    return QueryResult(columns=columns, rows=rows[:max_rows], truncated=truncated)


def _result_view(columns: list[str], rows: list[tuple], truncated: bool) -> dict[str, Any]:
    """The query result as a trace shows it: columns, JSON-safe rows, and the truncation flag."""
    shown = [[json_value(cell) for cell in row] for row in rows]
    return {"columns": columns, "rows": shown, "truncated": truncated}


def _error_text(error: Exception) -> str:
    """Return the first line of an error, short enough for the retry prompt."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    return text[:500]


def _write_sql(
    llm: Any, schema: str, question: str, params: dict[str, Any], note: str, row_count: int,
    attempt: int,
) -> str:
    """Ask the model for the SQL once, log it, and return it without code fences."""
    prompt = PromptTemplate(SQL_PROMPT).format(
        params=params_text(params), tables=schema, question=user_question(question) + note
    )
    started = time.perf_counter()
    with timed_stage("table_query"), llm_stage("table_sql"):
        response = llm.complete(prompt)
    code = sql_from_reply(str(response.text))
    logger.info(
        "structured_query", question=question, code=code, attempt=attempt, rows=row_count,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return code


def _log_failure(
    question: str, code: str, error: Exception, attempt: int, params: dict[str, Any],
    row_count: int,
) -> None:
    """Log one failed SQL attempt with its error, so retries can be reviewed later."""
    logger.warning(
        "structured_query_failed", question=question, code=code, error=str(error),
        error_type=type(error).__name__, attempt=attempt, params=sorted(params), rows=row_count,
    )


def _finished(
    result: QueryResult, code: str, question: str, row_count: int
) -> DatasetAnswer | None:
    """Return the answer for SQL that ran, or None when it matched no rows."""
    if not result.rows or all(cell is None for row in result.rows for cell in row):
        logger.info("structured_query_not_found", question=question, rows=row_count)
        return None
    return DatasetAnswer(
        answer=table_answer(format_result(result)), code=code, row_count=row_count,
        value=result_value(result),
    )
