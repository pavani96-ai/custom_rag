"""Tests for table answers: model-written SQL, guarded, run in a per-collection session.

The LLM is a scripted fake and PostgreSQL is a fake connection that records every statement
and returns scripted rows, so no provider or database is called.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import psycopg
import pytest

from app.config.settings import Settings
from app.db.database import AsyncDb
from app.db.dataset_access import collection_role
from app.rag.structured import table_query
from app.rag.structured.table_query import TableRef, TableSet

pytestmark = pytest.mark.anyio

DATASET_KEYS = ("id", "row_count", "columns")

CHILD_KEYS = {
    4: ("column_name", "table_name", "columns", "shape"), 3: ("column_name", "columns", "shape"),
}

COLLECTION = UUID("12345678-1234-5678-1234-567812345678")


class ScriptedLLM:
    """Returns the scripted SQL replies in order and records each filled prompt."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    model = "scripted"

    async def acomplete(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the next reply with Gemini-style token usage."""
        self.prompts.append(prompt)
        usage = {
            "prompt_token_count": len(prompt) // 4, "candidates_token_count": 20,
            "thoughts_token_count": 5,
        }
        return SimpleNamespace(text=self.replies.pop(0), raw={"usage_metadata": usage})


def statement_text(statement: Any) -> str:
    """Return a statement as text, whether it is a string or a psycopg sql object."""
    return statement if isinstance(statement, str) else statement.as_string(None)


class FakeCursor:
    """Records statements on its connection and returns the connection's scripted rows."""

    def __init__(self, conn: "FakeConnection") -> None:
        self.conn = conn
        self.rows: list[tuple[Any, ...]] = []
        self.description: list[SimpleNamespace] | None = None
        self.rowcount = 0

    async def __aenter__(self) -> "FakeCursor":
        """Return self so the cursor works as an async context manager."""
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    async def execute(self, statement: Any, params: Any = None) -> None:
        """Record the statement, then load its scripted result or raise its scripted error."""
        text = statement_text(statement)
        self.conn.log.append(text)
        self.conn.params.append(params)
        columns, self.rows = self.conn.respond(text)
        self.description = [SimpleNamespace(name=name) for name in columns]

    async def fetchall(self) -> list[tuple[Any, ...]]:
        """Return every scripted row."""
        return self.rows

    async def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        """Return the first scripted rows."""
        return self.rows[:size]

    async def fetchone(self) -> tuple[Any, ...] | None:
        """Return the first scripted row, or None."""
        return self.rows[0] if self.rows else None


class FakeConnection:
    """A read-only connection: sample reads return canned rows; model SQL pops scripted results.

    results holds one (columns, rows) pair or an exception per model query, in order.
    """

    def __init__(self, results: list[Any], samples: dict[str, list[tuple]] | None = None) -> None:
        self.results = list(results)
        self.samples = samples or {}
        self.log: list[str] = []
        self.params: list[Any] = []
        self.depth = 0

    def cursor(self) -> FakeCursor:
        """Return a new fake cursor."""
        return FakeCursor(self)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """Log BEGIN or SAVEPOINT, and ROLLBACK when the block raises."""
        self.log.append("BEGIN" if self.depth == 0 else "SAVEPOINT")
        self.depth += 1
        try:
            yield
        except Exception:
            self.log.append("ROLLBACK")
            raise
        finally:
            self.depth -= 1

    def respond(self, text: str) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Answer session setup and sample reads, then hand out the scripted results."""
        if text.startswith(("SET ", "SELECT set_config")):
            return [], []
        if text.endswith('ORDER BY "source_row" LIMIT %s'):
            table = text.split('FROM ds."')[1].split('"')[0]
            return [], self.samples.get(table, [])
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def model_queries(self) -> list[str]:
        """Return the statements that ran the model's SQL."""
        return [
            text
            for text in self.log
            if text.startswith(("SELECT", "WITH"))
            and "set_config" not in text
            and "LIMIT %s" not in text
        ]


def column(name: str, kind: str, values: list[str] | None = None) -> dict[str, Any]:
    """Build one column entry the way dataset metadata stores it."""
    return {"name": name, "label": name, "type": kind, "nulls": 0, "values": values or []}


def sales_tables() -> TableSet:
    """One sales table: a numeric amount and a short text item column."""
    columns = [column("amount", "numeric"), column("item", "text", ["ink", "pen"])]
    return TableSet(tables=[TableRef("t", "d_sales", columns)], row_count=2)


def patients_tables() -> TableSet:
    """A patients table whose visits column was stored as a child table."""
    main = TableRef(
        "t",
        "d_pat",
        [
            column("patient_id", "text"), column("blood_group", "text", ["AB+", "O+"]),
            column("visits", "text"),
        ],
        hidden=frozenset({"visits"}),
    )
    visits = TableRef(
        "visits", "d_vis", [column("visit_date", "date"), column("hba1c", "numeric")], parent="t"
    )
    return TableSet(tables=[main, visits], row_count=3)


async def ask(
    tables: TableSet, replies: list[str], results: list[Any], **kwargs: Any
) -> tuple[Any, ScriptedLLM, FakeConnection]:
    """Run ask_dataset_sql with scripted SQL and results; return the answer and the fakes."""
    llm = ScriptedLLM(replies)
    conn = FakeConnection(results, samples={"d_sales": [(1, Decimal("10.50"), "pen")]})
    result = await table_query.ask_dataset_sql(
        **{"settings": Settings(), "llm": llm, "db": AsyncDb(conn), "collection_id": COLLECTION,
           "tables": tables, "question": "Q?", **kwargs}
    )
    return result, llm, conn


async def test_one_sql_call_answers_with_the_computed_value() -> None:
    """The model writes SQL once; the computed value is the answer with no second call."""
    result, llm, conn = await ask(
        sales_tables(), ["SELECT sum(amount) AS total FROM t"], [(["total"], [(Decimal("15.00"),)])]
    )
    assert result.answer == "Computed from the table:\n\n15"
    assert result.code == "SELECT sum(amount) AS total FROM t"
    assert result.value == Decimal("15.00")
    assert len(llm.prompts) == 1
    assert conn.model_queries() == ['SELECT SUM(amount) AS total FROM ds."d_sales" AS t']


async def test_sql_runs_in_a_read_only_session_as_the_collection_role() -> None:
    """The session is read-only, runs as the collection's role, and has the time limit."""
    _, _, conn = await ask(
        sales_tables(), ["SELECT count(*) FROM t"], [(["count"], [(2,)])],
        settings=Settings(table_sql_timeout_ms=4321),
    )
    assert conn.log[0] == "BEGIN"
    assert conn.log[1] == "SET TRANSACTION READ ONLY"
    assert conn.log[2] == f'SET LOCAL ROLE "{collection_role(COLLECTION)}"'
    assert ("4321",) in conn.params
    assert collection_role(COLLECTION) == "rag_c_12345678123456781234567812345678"


async def test_earlier_values_are_bound_parameters() -> None:
    """$name becomes a psycopg placeholder; only the names the SQL uses are bound."""
    reply = "SELECT count(*) FROM t WHERE blood_group = $blood_group"
    params = {"blood_group": "AB+", "unused": "x"}
    _, llm, conn = await ask(patients_tables(), [reply], [(["n"], [(1,)])], params=params)
    assert conn.model_queries()[0].endswith("WHERE blood_group = %(blood_group)s")
    assert conn.params[-1] == {"blood_group": "AB+"}
    assert "$blood_group (text)" in llm.prompts[0]


async def test_failed_sql_is_retried_with_the_database_error() -> None:
    """A database error goes back to the model, and the failed query rolls back its savepoint."""
    error = psycopg.errors.UndefinedColumn('column "revenue" does not exist')
    result, llm, conn = await ask(
        sales_tables(), ["SELECT sum(revenue) FROM t", "SELECT sum(amount) FROM t"],
        [error, (["sum"], [(Decimal("15"),)])],
    )
    assert result is not None and result.value == Decimal("15")
    assert "Your earlier SQL for this question failed" in llm.prompts[1]
    assert 'column "revenue" does not exist' in llm.prompts[1]
    assert conn.log.count("SAVEPOINT") == 2 and "ROLLBACK" in conn.log


async def test_refused_sql_never_runs_and_is_retried_with_the_reason() -> None:
    """A query naming another table is refused by the guard before it reaches the database."""
    result, llm, conn = await ask(
        sales_tables(), ["SELECT * FROM ds.d_other_collection", "SELECT count(*) FROM t"],
        [(["n"], [(2,)])],
    )
    assert result.value == 2
    assert "without a schema" in llm.prompts[1]
    assert not any("d_other_collection" in text for text in conn.log)


async def test_retries_stop_at_the_limit() -> None:
    """After the allowed retries the answer is None, with one model call per attempt."""
    error = psycopg.errors.UndefinedColumn("no")
    result, llm, _ = await ask(
        sales_tables(), ["SELECT nope FROM t"] * 3, [error] * 3,
        settings=Settings(table_query_retries=2),
    )
    assert result is None
    assert len(llm.prompts) == 3


async def test_a_query_matching_no_rows_is_retried_once() -> None:
    """An empty result goes back to the model once; a second empty result ends with None."""
    result, llm, _ = await ask(
        sales_tables(), ["SELECT a FROM t", "SELECT b FROM t"], [(["a"], []), (["b"], [(7,)])]
    )
    assert result is not None and result.value == 7
    assert "matched no rows" in llm.prompts[1]
    empty, llm, _ = await ask(
        sales_tables(), ["SELECT a FROM t"] * 3, [(["a"], [])] * 3,
        settings=Settings(table_query_retries=2),
    )
    assert empty is None and len(llm.prompts) == 2


async def test_not_found_reply_returns_none() -> None:
    """NOT_FOUND means the table lacks the column or record, so there is no table answer."""
    result, _, conn = await ask(sales_tables(), ["NOT_FOUND"], [])
    assert result is None
    assert conn.model_queries() == []


class MetadataDb:
    """App Db that answers the dataset_tables and dataset_child_tables lookups."""

    def __init__(self, dataset: tuple | None, children: list[tuple]) -> None:
        self.dataset = dataset
        self.children = children

    async def query_one(self, statement: str, params: object = None) -> dict | None:
        """Return the dataset row."""
        if self.dataset is None:
            return None
        return dict(zip(DATASET_KEYS, self.dataset, strict=True))

    async def query(self, statement: str, params: object = None) -> list[dict]:
        """Return the child rows."""
        return [dict(zip(CHILD_KEYS[len(row)], row, strict=True)) for row in self.children]


async def test_table_set_is_none_for_a_table_outside_the_collection() -> None:
    """A table that is not registered in the collection is never described or read."""
    conn = MetadataDb(None, [])
    assert await table_query.table_set(conn, COLLECTION, [("t", "d_x")]) is None  # type: ignore


async def test_readonly_db_sets_read_only_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The table is read over a read-only connection limited to TABLE_SQL_TIMEOUT_MS."""
    captured: dict = {}

    @asynccontextmanager
    async def fake_connect(url: str, **kwargs: object) -> AsyncIterator[str]:
        """Record the connection arguments."""
        captured["url"] = url
        captured.update(kwargs)
        yield "db"

    monkeypatch.setattr(table_query, "connect_async_db", fake_connect)
    settings = Settings(
        readonly_database_url="postgresql://reader@db/rag", table_sql_timeout_ms=7000
    )
    async with table_query.readonly_db(settings) as db:
        assert db == "db"
    assert captured["url"] == "postgresql://reader@db/rag"
    assert "default_transaction_read_only=on" in captured["options"]
    assert "statement_timeout=7000" in captured["options"]
