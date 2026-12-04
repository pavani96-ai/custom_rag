"""Answer a question from datasets: the model writes one DuckDB SELECT, and we run it.

The SQL runs on a locked, in-memory copy of the one table, or of the few tables a plan step
joins (see duck_tables). Values from earlier
plan steps are bound as $name parameters, so they are never typed into the SQL. When the SQL
fails, the SQL and DuckDB's error go back to the model, up to the retry limit.
"""

import re
import time
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd
from llama_index.core import PromptTemplate

from app.observability import get_logger
from app.observability.tracing import timed_stage
from app.rag.structured import duck_tables

logger = get_logger(__name__)

NOT_FOUND_MARKER = "NOT_FOUND"
# Table answers are the computed value under this lead. No second model call writes a sentence.
TABLE_ANSWER_LEAD = "Computed from the table:"
SAMPLE_ROWS = 3
DEFAULT_RETRIES = 2
DEFAULT_TIMEOUT_MS = 15000
# Most result rows kept for the answer and for later steps.
MAX_RESULT_ROWS = 50
FENCE_PATTERN = re.compile(r"```(?:sql|duckdb)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

SQL_PROMPT = (
    "Write one DuckDB SQL SELECT statement that answers the question from these tables.\n"
    "Rules:\n"
    "- Use only the tables and columns listed below, with their exact names.\n"
    "- Write one SELECT (WITH is fine). No other statement types and no semicolon-separated "
    "statements.\n"
    "- A child table joins to its parent table on source_row (shown next to each child table). "
    "A record's list items, such as a patient's visits or an order's items, are rows in the "
    "child table. Separate main tables join on shared columns, such as an ID or code.\n"
    "- Return only the columns that answer the question, with clear column aliases.\n"
    "- Compare text case-insensitively with lower(). When a column lists its values, filter "
    "with = on the exact listed value the question means. Use ILIKE only to search inside free "
    "text: a pattern such as '%manager%' also matches 'Assistant Manager'.\n"
    "{params}"
    "- If the tables do not hold the needed column or record, reply with exactly "
    f"{NOT_FOUND_MARKER} and nothing else. Never guess a value.\n"
    "Reply with the SQL only.\n\n"
    "{tables}\n\n"
    "Question: {question}\n"
    "SQL:"
)
PARAMS_RULE = (
    "- These values come from earlier steps. Use them as parameters by name and never type "
    "their values: {names}. A list parameter works with = ANY($name).\n"
)
RETRY_NOTE = (
    "\n\nYour earlier SQL for this question failed.\nSQL:\n{code}\nError: {error}\n"
    "Write corrected SQL. Check the table and column names above."
)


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


def params_text(params: dict[str, Any]) -> str:
    """Describe the parameters for the prompt, or nothing when there are none."""
    if not params:
        return ""
    names = ", ".join(_param_line(name, value) for name, value in params.items())
    return PARAMS_RULE.format(names=names)


def _param_line(name: str, value: Any) -> str:
    """Describe one parameter. A record lists its fields, read as $name.field in SQL."""
    if isinstance(value, dict) and value:
        fields = ", ".join(str(key) for key in value)
        first = next(iter(value))
        return f"${name} (record with fields {fields}; read a field as ${name}.{first})"
    return f"${name} ({kind_of(value)})"


def kind_of(value: Any) -> str:
    """Name the kind of a parameter value for the prompt."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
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


def result_value(result: duck_tables.QueryResult) -> Any:
    """Shape the rows: one value, a list for one column, a dict for one row, or a list of dicts."""
    if len(result.columns) == 1:
        values = [row[0] for row in result.rows]
        return values[0] if len(values) == 1 else values
    records = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
    return records[0] if len(records) == 1 else records


def format_value(value: Any) -> str:
    """Write one cell for the answer. Floats get at most 4 decimals and no exponent."""
    if isinstance(value, float) and value == value and abs(value) < 1e15:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat() if value == value.normalize() else value.isoformat()
    return str(value)


def format_result(result: duck_tables.QueryResult) -> str:
    """Write the result as text: a value, one value per line, or `column: value` lines."""
    if len(result.columns) == 1:
        lines = [format_value(row[0]) for row in result.rows]
    else:
        lines = [_row_text(result.columns, row) for row in result.rows]
    if result.truncated:
        lines.append(f"(showing the first {MAX_RESULT_ROWS} rows)")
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
    *,
    llm: Any,
    question: str,
    row_count: int,
    frame: pd.DataFrame | None = None,
    frames: dict[str, pd.DataFrame] | None = None,
    params: dict[str, Any] | None = None,
    retries: int = DEFAULT_RETRIES,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> DatasetAnswer | None:
    """Answer from the tables with one model-written SELECT, retrying failed SQL with its error.

    frame is one dataset, loaded as table t. frames maps a table name to each dataset when a
    question joins several. Return None when the model says the tables lack the data, when the
    query returns no rows, or when every attempt fails. One model call per attempt; no call
    writes a sentence.
    """
    params = params or {}
    tables = _split_all(frame, frames)
    con = duck_tables.build_database(tables)
    try:
        schema = duck_tables.describe_tables(con, tables, SAMPLE_ROWS)
        note = ""
        for attempt in range(retries + 1):
            code = _write_sql(llm, schema, question, params, note, row_count, attempt)
            if code == NOT_FOUND_MARKER or code.startswith(NOT_FOUND_MARKER):
                logger.info("structured_query_not_found", question=question, rows=row_count)
                return None
            try:
                result = duck_tables.run_select(con, code, params, timeout_ms, MAX_RESULT_ROWS)
            except (duckdb.Error, duck_tables.UnsafeQueryError) as error:
                _log_failure(question, code, error, attempt, params, row_count)
                note = RETRY_NOTE.format(code=code, error=str(error)[:500])
                continue
            return _finished(result, code, question, row_count)
    finally:
        con.close()
    return None


def _split_all(
    frame: pd.DataFrame | None, frames: dict[str, pd.DataFrame] | None
) -> list[duck_tables.TableData]:
    """Split one dataset into table t, or each named dataset into its own tables."""
    if frames:
        return [
            table
            for name, named_frame in frames.items()
            for table in duck_tables.split_tables(named_frame, name)
        ]
    if frame is None:
        raise ValueError("Give frame or frames.")
    return duck_tables.split_tables(frame)


def _write_sql(
    llm: Any,
    schema: str,
    question: str,
    params: dict[str, Any],
    note: str,
    row_count: int,
    attempt: int,
) -> str:
    """Ask the model for the SQL once, log it, and return it without code fences."""
    started = time.perf_counter()
    with timed_stage("table_query"):
        reply = llm.predict(
            PromptTemplate(SQL_PROMPT),
            params=params_text(params),
            tables=schema,
            question=question + note,
        )
    code = sql_from_reply(str(reply))
    logger.info(
        "structured_query",
        question=question,
        code=code,
        attempt=attempt,
        rows=row_count,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return code


def _log_failure(
    question: str,
    code: str,
    error: Exception,
    attempt: int,
    params: dict[str, Any],
    row_count: int,
) -> None:
    """Log one failed SQL attempt with its error, so retries can be reviewed later."""
    logger.warning(
        "structured_query_failed",
        question=question,
        code=code,
        error=str(error),
        attempt=attempt,
        params=sorted(params),
        rows=row_count,
    )


def _finished(
    result: duck_tables.QueryResult, code: str, question: str, row_count: int
) -> DatasetAnswer | None:
    """Return the answer for SQL that ran, or None when it matched no rows."""
    if not result.rows or all(cell is None for row in result.rows for cell in row):
        logger.info("structured_query_not_found", question=question, rows=row_count)
        return None
    return DatasetAnswer(
        answer=table_answer(format_result(result)),
        code=code,
        row_count=row_count,
        value=result_value(result),
    )
