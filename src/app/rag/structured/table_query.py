"""Table questions: find and describe the tables, have the model write SQL, and run it.

The tables are found through dataset_tables for this collection only, and described (columns,
types, short value lists, child tables, sample rows) for the SQL prompt; the same descriptions
make the table cards (table_cards.py) that document search indexes in place of the rows. The model
writes one PostgreSQL SELECT. It goes through the guard (sql_guard), then runs inside the
collection session (access): a read-only transaction under the collection's role, with time and
memory limits. Values from earlier plan steps are bound parameters, never text in the SQL. When
the SQL is refused or fails, the SQL and the error go back to the model, up to the retry limit.
"""

import datetime
import re
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg
import structlog
from llama_index.core import PromptTemplate
from psycopg import sql

from app.config.settings import Settings
from app.db.database import AsyncDb, TableRows, connect_async_db
from app.db.dataset_access import collection_session
from app.exception_handling.exceptions import UnsafeQueryError
from app.guardrails.untrusted import user_question
from app.observability.metrics import llm_stage, record_table_query_failure
from app.observability.tracing import json_value, record_query, record_step, timed_stage
from app.rag.prompts.prompts import (
    NO_ROWS_NOTE,
    NOT_FOUND_MARKER,
    PARAMS_RULE,
    RETRY_NOTE,
    SQL_PROMPT,
)
from app.rag.structured.sql_guard import guard
from app.rag.structured.table_ingest import MAIN_TABLE, ROW_KEY, child_name, safe_name

# Table catalog, SQL-prompt descriptions, and table cards.

TYPE_NAMES = {"numeric": "NUMERIC", "date": "DATE", "text": "TEXT"}
MAX_VALUE_CHARS = 40
SHAPE_NOTES = {
    "dict": "record with fields {fields}", "dict_list": "list of records with fields {fields}",
    "value_list": "list of values",
}


@dataclass(frozen=True)
class TableRef:
    """One table the SQL may name: its short name, stored table, columns, and parent.

    hidden lists main-table columns replaced by child tables; their raw text is not shown.
    """

    name: str
    table: str
    columns: list[dict[str, Any]]
    parent: str | None = None
    hidden: frozenset[str] = field(default_factory=frozenset)

    def shown_columns(self) -> list[dict[str, Any]]:
        """Return the columns shown to the model, without hidden nested-text columns."""
        return [column for column in self.columns if column["name"] not in self.hidden]


@dataclass(frozen=True)
class TableSet:
    """The tables for one question, main tables first, and the first main table's row count."""

    tables: list[TableRef]
    row_count: int

    def names(self) -> dict[str, str]:
        """Map each short name to its stored table, for the guard."""
        return {ref.name: ref.table for ref in self.tables}


async def table_set(
    db: AsyncDb, collection_id: UUID, tables: Sequence[tuple[str, str]]
) -> TableSet | None:
    """Return the named datasets of this collection with their child tables.

    tables lists (short name, stored table) pairs. Returns None when any is not in the
    collection, so a question can never reach another collection's table.
    """
    refs: list[TableRef] = []
    counts: list[int] = []
    for short_name, table_name in tables:
        found = await _dataset_row(db, collection_id, table_name)
        if found is None:
            return None
        dataset_id, row_count, columns = found
        children = await _child_rows(db, dataset_id)
        hidden = hidden_columns(children)
        refs.append(TableRef(short_name, table_name, columns, hidden=hidden))
        refs.extend(_child_ref(short_name, child) for child in children)
        counts.append(row_count)
    if not refs:
        return None
    return TableSet(tables=refs, row_count=counts[0])


CHILD_ROWS_SQL = """
    SELECT column_name, table_name, columns, shape FROM dataset_child_tables
    WHERE dataset_id = %s ORDER BY column_name
"""


async def _dataset_row(
    db: AsyncDb, collection_id: UUID, table_name: str
) -> tuple[UUID, int, list[dict[str, Any]]] | None:
    """Return the dataset's id, row count, and columns when it is in the collection."""
    row = await db.query_one(
        """
        SELECT id, row_count, columns FROM dataset_tables
        WHERE collection_id = %s AND table_name = %s
        """,
        (collection_id, table_name),
    )
    return None if row is None else (row["id"], int(row["row_count"]), list(row["columns"]))


async def _child_rows(db: AsyncDb, dataset_id: UUID) -> list[dict[str, Any]]:
    """Return column_name, table_name, columns, and shape for each child table of a dataset."""
    return await db.query(CHILD_ROWS_SQL, (dataset_id,))


def hidden_columns(children: list[dict[str, Any]]) -> frozenset[str]:
    """Return the main-table columns whose cells live in child tables."""
    return frozenset(child["column_name"] for child in children)


def _child_ref(main_name: str, child: dict[str, Any]) -> TableRef:
    """Build the reference of one child table, named after its column."""
    name = child_name(child["column_name"], main_name)
    return TableRef(name, child["table_name"], list(child["columns"]), parent=main_name)


async def nested_column_notes(db: AsyncDb, table_name: str) -> dict[str, str]:
    """Describe the list and record columns of a dataset by the fields inside them.

    Returns {column name: note}, for example {"items": "list of records with fields sku,
    qty"}, from the child-table metadata. Plain columns are left out.
    """
    rows = await db.query(
        """
        SELECT c.column_name, c.columns, c.shape FROM dataset_child_tables c
        JOIN dataset_tables d ON d.id = c.dataset_id
        WHERE d.table_name = %s ORDER BY c.column_name
        """,
        (table_name,),
    )
    return {str(row["column_name"]): _shape_note(row["columns"], row["shape"]) for row in rows}


def _shape_note(columns: list[dict[str, Any]], shape: str) -> str:
    """Write the note for one nested column from its child columns and shape."""
    fields = ", ".join(str(column["label"]) for column in columns)
    return SHAPE_NOTES.get(shape, "list of values").format(fields=fields)


async def describe_tables(db: AsyncDb, tables: Sequence[TableRef], samples: int) -> str:
    """Describe each table for the prompt: columns, types, short value lists, sample rows."""
    return "\n\n".join([await _describe_table(db, ref, samples) for ref in tables])


async def _describe_table(db: AsyncDb, ref: TableRef, samples: int) -> str:
    """Describe one table; a child table says how it joins to its parent."""
    columns = ref.shown_columns()
    query = sample_query(ref, columns)
    rows = (await db.query_table(query, (int(samples),), int(samples))).rows
    return describe_text(ref, columns, [tuple(short_cell(cell) for cell in row) for row in rows])


def describe_text(
    ref: TableRef, columns: list[dict[str, Any]], rows: list[tuple[Any, ...]]
) -> str:
    """Write one table's description: columns with types and values, then its sample rows."""
    lines = [f"  - {ROW_KEY} (INTEGER)", *(_column_line(column) for column in columns)]
    sample = "\n".join(f"  {_sample_row_text(row)}" for row in rows)
    joins = "" if ref.parent is None else f" (join to {ref.parent} on {ROW_KEY})"
    return f"Table {ref.name}{joins}:\n" + "\n".join(lines) + f"\n  Sample rows:\n{sample}"


def _column_line(column: dict[str, Any]) -> str:
    """Describe one column; a text column with few distinct values lists them."""
    kind = TYPE_NAMES.get(str(column.get("type")), "TEXT")
    line = f"  - {column['name']} ({kind})"
    values = column.get("values") or []
    if not values:
        return line
    shown = ", ".join(repr(str(value)[:MAX_VALUE_CHARS]) for value in values)
    return f"{line} values: {shown}"


def sample_query(ref: TableRef, columns: list[dict[str, Any]]) -> sql.Composed:
    """Build the query that reads a table's first rows of the shown columns (LIMIT %s)."""
    names = [sql.Identifier(ROW_KEY), *(sql.Identifier(c["name"]) for c in columns)]
    return sql.SQL("SELECT {} FROM ds.{} ORDER BY {} LIMIT %s").format(
        sql.SQL(", ").join(names), sql.Identifier(ref.table), sql.Identifier(ROW_KEY)
    )


def _sample_row_text(row: tuple[Any, ...]) -> str:
    """Write a sample row: text quoted, numbers and dates plain, missing cells as NULL."""
    return "(" + ", ".join(_cell_text(cell) for cell in row) + ")"


def _cell_text(cell: Any) -> str:
    """Write one sample cell the way SQL would spell it."""
    if cell is None:
        return "NULL"
    return repr(cell) if isinstance(cell, str) else str(cell)


def short_cell(cell: Any) -> Any:
    """Cut long text cells, so uploaded text cannot fill the prompt."""
    if isinstance(cell, str) and len(cell) > MAX_VALUE_CHARS:
        return cell[:MAX_VALUE_CHARS] + "..."
    return cell


# Model-written SQL: prompt, guard, run, and format.

logger = structlog.get_logger(__name__)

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


# Column names and rows of a finished SELECT, and whether the row cap cut it short.
QueryResult = TableRows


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
        lines = [_result_row_text(result.columns, row) for row in result.rows]
    if result.truncated:
        lines.append(f"(showing the first {len(result.rows)} rows)")
    return "\n".join(lines)


def _result_row_text(columns: list[str], row: tuple[Any, ...]) -> str:
    """Write one result row as `column: value` pairs."""
    return "; ".join(
        f"{name}: {format_value(cell)}" for name, cell in zip(columns, row, strict=True)
    )


def table_answer(value: str) -> str:
    """Present the computed value under a fixed lead line."""
    return f"{TABLE_ANSWER_LEAD}\n\n{value.strip()}"


async def ask_dataset_sql(
    *, settings: Settings, llm: Any, db: AsyncDb, collection_id: UUID, tables: TableSet,
    question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer from the tables with one model-written SELECT, retrying failed SQL with its error.

    db is a rag_readonly connection. Everything runs in one collection session, so the SQL
    can read only this collection's tables. Return None when the model says the tables lack the
    data, when the query returns no rows twice (the first empty result is retried once, with a
    note), or when every attempt fails. One model call per attempt; no call writes a sentence.
    """
    params = params or {}
    bound = bind_params(params)
    timeout, work_mem = settings.table_sql_timeout_ms, settings.table_sql_work_mem
    async with collection_session(db, collection_id, timeout, work_mem) as session:
        with timed_stage("table_describe"):
            schema = await describe_tables(session, tables.tables, settings.table_sample_rows)
        note = ""
        empty_retried = False  # a query that matched no rows is retried once, not every time
        for attempt in range(settings.table_query_retries + 1):
            code = await _write_sql(
                llm, schema, question, params, note, tables.row_count, attempt
            )
            if code.startswith(NOT_FOUND_MARKER):
                logger.info("structured_query_not_found", question=question, rows=tables.row_count)
                record_table_query_failure("not_found")
                return None
            try:
                result = await run_select(
                    session, code, tables.names(), bound, settings.table_max_result_rows
                )
            except (psycopg.Error, UnsafeQueryError) as error:
                logger.warning(
                    "structured_query_failed", question=question, code=code, error=str(error),
                    error_type=type(error).__name__, attempt=attempt, params=sorted(params),
                    rows=tables.row_count,
                )
                record_table_query_failure(failure_reason(error))
                note = RETRY_NOTE.format(code=code, error=_error_text(error))
                continue
            record_query(code, result.columns, result.rows)
            answer = _finished(result, code, question, tables.row_count)
            if answer is not None:
                return answer
            note = NO_ROWS_NOTE.format(code=code)
            if empty_retried:
                return None
            empty_retried = True
    return None


async def run_select(
    db: AsyncDb, code: str, names: dict[str, str], bound: dict[str, Any], max_rows: int,
) -> QueryResult:
    """Guard the SQL, then run it in a savepoint so a failure leaves the session usable.

    Keeps at most max_rows rows (TABLE_MAX_RESULT_ROWS) and marks the result truncated past it.
    """
    guarded = guard(code, names, bound)
    values = {name: bound[name] for name in guarded.params}
    with timed_stage("table_sql_run"):
        async with db.transaction():
            parameters = {name: json_value(value) for name, value in values.items()}
            record_step(input=code, metadata={"parameters": parameters})
            result = await db.query_table(guarded.sql, values, max_rows)
        record_step(output=_result_view(result.columns, result.rows, result.truncated))
    return result


def _result_view(columns: list[str], rows: list[tuple], truncated: bool) -> dict[str, Any]:
    """The query result as a trace shows it: columns, JSON-safe rows, and the truncation flag."""
    shown = [[json_value(cell) for cell in row] for row in rows]
    return {"columns": columns, "rows": shown, "truncated": truncated}


def _error_text(error: Exception) -> str:
    """Return the first line of an error, short enough for the retry prompt."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    return text[:500]


async def _write_sql(
    llm: Any, schema: str, question: str, params: dict[str, Any], note: str, row_count: int,
    attempt: int,
) -> str:
    """Ask the model for the SQL once, log it, and return it without code fences."""
    prompt = PromptTemplate(SQL_PROMPT).format(
        params=params_text(params), tables=schema, question=user_question(question) + note
    )
    started = time.perf_counter()
    with timed_stage("table_query"), llm_stage("table_sql"):
        response = await llm.acomplete(prompt)
    code = sql_from_reply(str(response.text))
    logger.info(
        "structured_query", question=question, code=code, attempt=attempt, rows=row_count,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return code


def failure_reason(error: Exception) -> str:
    """Name a failed SQL attempt for the failure counter: guard, timeout, or sql_error."""
    if isinstance(error, UnsafeQueryError):
        return "guard"
    if isinstance(error, psycopg.errors.QueryCanceled):
        return "timeout"
    return "sql_error"


def _finished(
    result: QueryResult, code: str, question: str, row_count: int
) -> DatasetAnswer | None:
    """Return the answer for SQL that ran, or None when it matched no rows."""
    if not result.rows or all(cell is None for row in result.rows for cell in row):
        logger.info("structured_query_not_found", question=question, rows=row_count)
        record_table_query_failure("no_rows")
        return None
    return DatasetAnswer(
        answer=table_answer(format_result(result)), code=code, row_count=row_count,
        value=result_value(result),
    )


# Answering a table question.

__all__ = [
    "NOT_FOUND_MARKER", "TABLE_ANSWER_LEAD", "DatasetAnswer", "answer_from_dataset",
    "answer_from_datasets", "nested_column_notes", "readonly_db", "table_answer",
]


@asynccontextmanager
async def readonly_db(settings: Settings) -> AsyncIterator[AsyncDb]:
    """Open a read-only rag_readonly connection limited to TABLE_SQL_TIMEOUT_MS per statement."""
    timeout = int(settings.table_sql_timeout_ms)
    options = f"-c default_transaction_read_only=on -c statement_timeout={timeout}"
    async with connect_async_db(settings.readonly_database_url, options=options) as db:
        yield db


async def answer_from_dataset(
    *, settings: Settings, llm: Any, app_db: AsyncDb, collection_id: UUID, table_name: str,
    question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer a question about one dataset in a collection. Return None if it is not there.

    params are values from earlier steps, bound as $name parameters in the generated SQL.
    """
    with timed_stage("table_lookup"):
        tables = await table_set(app_db, collection_id, [(MAIN_TABLE, table_name)])
    if tables is None:
        return None
    return await _ask(settings, llm, collection_id, tables, question, params)


async def answer_from_datasets(
    *, settings: Settings, llm: Any, app_db: AsyncDb, collection_id: UUID,
    tables: list[tuple[str, str]], question: str, params: dict[str, Any] | None = None,
) -> DatasetAnswer | None:
    """Answer one question that joins several datasets. Return None if any is not there.

    tables lists (name in the SQL, internal table name) pairs; the first is the main table.
    """
    with timed_stage("table_lookup"):
        found = await table_set(app_db, collection_id, tables)
    if found is None:
        return None
    return await _ask(settings, llm, collection_id, found, question, params)


async def _ask(
    settings: Settings, llm: Any, collection_id: UUID, tables: TableSet, question: str,
    params: dict[str, Any] | None,
) -> DatasetAnswer | None:
    """Open a read-only connection and let the model's SQL answer from the tables."""
    async with readonly_db(settings) as readonly:
        return await ask_dataset_sql(
            settings=settings, llm=llm, db=readonly, collection_id=collection_id,
            tables=tables, question=question, params=params,
        )
