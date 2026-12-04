"""Tests for table answers: model-written SQL on a locked in-memory DuckDB copy of one table.

The LLM is a scripted fake, so no provider is called. DuckDB runs in memory in the test.
"""

import datetime
from decimal import Decimal
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import duckdb
import pandas as pd
import pytest

from app.config.settings import Settings
from app.rag.structured import duck_tables, query, sql_query


class ScriptedLLM:
    """Returns the scripted SQL replies in order and records each filled prompt."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def predict(self, prompt: Any, **kwargs: Any) -> str:
        """Record the filled prompt and return the next scripted reply."""
        self.prompts.append(prompt.format(**kwargs))
        return self.replies.pop(0)


class FakeCursor:
    """Returns one canned row for the dataset lookup, or nothing."""

    def __init__(self, row: tuple | None) -> None:
        self.row = row

    def __enter__(self) -> "FakeCursor":
        """Return self so the cursor works as a context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    def execute(self, statement: object, params: object = None) -> None:
        """Accept the parameterized lookup."""

    def fetchone(self) -> tuple | None:
        """Return the canned row."""
        return self.row


class FakeConnection:
    """Hands out one FakeCursor for every cursor() call."""

    def __init__(self, row: tuple | None) -> None:
        self.cursor_obj = FakeCursor(row)

    def cursor(self) -> FakeCursor:
        """Return the shared fake cursor."""
        return self.cursor_obj


def sales_frame() -> pd.DataFrame:
    """A small typed frame: two decimal amounts and one text column."""
    amounts = [Decimal("10.50"), Decimal("4.50")]
    return pd.DataFrame({"source_row": [1, 2], "amount": amounts, "item": ["pen", "ink"]})


def patients_frame() -> pd.DataFrame:
    """Medical-record shaped rows: a dict cell, a list of dicts, and a list of plain values."""
    return pd.DataFrame(
        {
            "source_row": [1, 2, 3],
            "patient_id": ["SYN-1", "SYN-2", "SYN-3"],
            "blood_group": ["AB+", "O+", "AB+"],
            "age": [Decimal("73"), Decimal("41"), Decimal("55")],
            "date_of_birth": [datetime.date(1953, 1, 2), None, datetime.date(1971, 5, 6)],
            "insurance": [{"provider": "Acme", "policy": {"number": "P-1"}}, None, None],
            "visits": [
                [{"visit_date": "2026-02-18", "labs": {"hba1c_percent": 7.1, "ldl": 169}}],
                [{"visit_date": "2026-03-01", "labs": {"hba1c_percent": 5.2}}],
                [],
            ],
            "allergies": [["Sulfa drugs"], [], ["Penicillin", "Sulfa drugs"]],
        }
    )


def ask(frame: pd.DataFrame, replies: list[str], **kwargs: Any) -> tuple[Any, ScriptedLLM]:
    """Run ask_dataset_sql with scripted SQL replies and return the result and the fake."""
    llm = ScriptedLLM(replies)
    result = sql_query.ask_dataset_sql(
        llm=llm, frame=frame, question="Q?", row_count=len(frame), **kwargs
    )
    return result, llm


def test_split_tables_flattens_nested_cells() -> None:
    """Dicts become columns, lists of dicts and plain lists become child tables on source_row."""
    tables = {table.name: table for table in duck_tables.split_tables(patients_frame())}
    assert set(tables) == {"t", "visits", "allergies"}
    assert "insurance_provider" in tables["t"].columns
    assert "insurance_policy_number" in tables["t"].columns
    visit_columns = ["source_row", "visit_date", "labs_hba1c_percent", "labs_ldl"]
    assert tables["visits"].columns == visit_columns
    assert tables["allergies"].rows[1] == {"source_row": 3, "value": "Penicillin"}


def test_child_table_with_no_items_still_has_its_key_column() -> None:
    """An all-empty list column still makes a queryable child table."""
    frame = pd.DataFrame({"source_row": [1], "tags": [[]]})
    con = duck_tables.build_database(duck_tables.split_tables(frame))
    assert con.execute('SELECT count(*) FROM "tags"').fetchone() == (0,)


def test_one_sql_call_answers_with_the_computed_value() -> None:
    """The model writes SQL once; the computed value is the answer with no second call."""
    result, llm = ask(sales_frame(), ["SELECT sum(amount) AS total FROM t"])
    assert result.answer == "Computed from the table:\n\n15"
    assert result.code == "SELECT sum(amount) AS total FROM t"
    assert result.value == 15.0
    assert len(llm.prompts) == 1


def test_prompt_lists_tables_columns_types_and_samples() -> None:
    """The model sees every table, each column with its DuckDB type, and sample rows."""
    _, llm = ask(patients_frame(), ["SELECT count(*) FROM t"])
    prompt = llm.prompts[0]
    assert "Table t:" in prompt and "- age (BIGINT)" in prompt
    assert "Table visits (join to t on source_row):" in prompt
    assert "- labs_hba1c_percent (DOUBLE)" in prompt
    assert "Sample rows:" in prompt


def test_code_fences_are_removed() -> None:
    """SQL inside a markdown fence still runs."""
    result, _ = ask(sales_frame(), ["```sql\nSELECT count(*) FROM t\n```"])
    assert result.value == 2


def test_join_to_child_table_finds_the_highest_lab_value() -> None:
    """The PE4 shape: highest HbA1c over all visits, joined back to the patient."""
    reply = (
        "SELECT t.patient_id, t.blood_group FROM t JOIN visits v USING (source_row) "
        "ORDER BY v.labs_hba1c_percent DESC LIMIT 1"
    )
    result, _ = ask(patients_frame(), [reply])
    assert result.value == {"patient_id": "SYN-1", "blood_group": "AB+"}
    assert result.answer == "Computed from the table:\n\npatient_id: SYN-1; blood_group: AB+"


def test_earlier_value_is_a_bound_parameter_inside_a_subquery() -> None:
    """The PE5 shape: a $parameter is visible everywhere, including subqueries."""
    reply = (
        "SELECT count(*) FROM t WHERE blood_group = $blood_group "
        "AND patient_id NOT IN (SELECT patient_id FROM t WHERE age > $min_age)"
    )
    result, llm = ask(
        patients_frame(), [reply], params={"blood_group": "AB+", "min_age": 60, "unused": "x"}
    )
    assert result.value == 1
    assert "$blood_group (text)" in llm.prompts[0]
    assert "AB+" not in reply


def test_record_parameter_lists_its_fields_and_reads_by_field() -> None:
    """The PE4 shape: a one-row result from an earlier step is a record read as $name.field."""
    reply = "SELECT blood_group FROM t WHERE patient_id = $top.patient_id"
    record = {"patient_id": "SYN-1", "hba1c": 7.1}
    result, llm = ask(patients_frame(), [reply], params={"top": record})
    assert result.value == "AB+"
    assert "$top (record with fields patient_id, hba1c; read a field as $top.patient_id)" in (
        llm.prompts[0]
    )


def test_list_parameter_works_with_any() -> None:
    """A list value from an earlier step binds as a list."""
    reply = "SELECT count(*) FROM t WHERE patient_id = ANY($ids)"
    result, _ = ask(patients_frame(), [reply], params={"ids": ["SYN-1", "SYN-3"]})
    assert result.value == 2


def test_several_rows_become_a_list_and_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """One column over several rows is a list; past the cap the answer says it was cut."""
    monkeypatch.setattr(sql_query, "MAX_RESULT_ROWS", 2)
    result, _ = ask(patients_frame(), ["SELECT patient_id FROM t ORDER BY source_row"])
    assert result.value == ["SYN-1", "SYN-2"]
    assert result.answer.endswith("SYN-1\nSYN-2\n(showing the first 2 rows)")


def test_failed_sql_is_retried_with_the_duckdb_error() -> None:
    """A wrong column goes back to the model with DuckDB's error, and the fixed SQL answers."""
    result, llm = ask(sales_frame(), ["SELECT sum(revenue) FROM t", "SELECT sum(amount) FROM t"])
    assert result is not None and result.value == 15.0
    assert len(llm.prompts) == 2
    assert "Your earlier SQL for this question failed" in llm.prompts[1]
    assert 'Referenced column "revenue" not found' in llm.prompts[1]


def test_retries_stop_at_the_limit() -> None:
    """After the allowed retries the answer is None, with one model call per attempt."""
    result, llm = ask(sales_frame(), ["SELECT nope FROM t"] * 3, retries=2)
    assert result is None
    assert len(llm.prompts) == 3


def test_failures_are_logged_with_the_sql(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each failed attempt is logged with the question, the SQL, and the error."""
    logged = Mock()
    monkeypatch.setattr(sql_query, "logger", logged)
    ask(sales_frame(), ["SELECT nope FROM t"], retries=0)
    assert logged.warning.call_args.args == ("structured_query_failed",)
    assert logged.warning.call_args.kwargs["code"] == "SELECT nope FROM t"
    assert logged.info.call_args_list[0].kwargs["question"] == "Q?"


@pytest.mark.parametrize(
    "reply",
    [
        "SELECT * FROM read_csv('/etc/passwd')",
        "COPY t TO '/tmp/out.csv'",
        "ATTACH '/tmp/other.db'",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "DELETE FROM t",
        "SELECT 1; DROP TABLE t",
    ],
)
def test_unsafe_sql_never_runs(reply: str) -> None:
    """Files, extensions, settings, writes, and second statements are all rejected."""
    result, _ = ask(sales_frame(), [reply], retries=0)
    assert result is None


def test_rejected_statement_leaves_the_table_intact() -> None:
    """A rejected DELETE is never executed, so a later query still sees every row."""
    tables = duck_tables.split_tables(sales_frame())
    con = duck_tables.build_database(tables)
    with pytest.raises(duck_tables.UnsafeQueryError):
        duck_tables.run_select(con, "DELETE FROM t", {}, 5000, 10)
    assert con.execute("SELECT count(*) FROM t").fetchone() == (2,)


def test_slow_query_is_interrupted() -> None:
    """A query past the time limit is stopped instead of running on."""
    con = duck_tables.build_database(duck_tables.split_tables(sales_frame()))
    with pytest.raises(duckdb.InterruptException):
        duck_tables.run_select(con, "SELECT count(*) FROM range(100000000000)", {}, 200, 10)


def test_not_found_reply_returns_none() -> None:
    """NOT_FOUND means the table lacks the column or record, so there is no table answer."""
    result, _ = ask(sales_frame(), ["NOT_FOUND"])
    assert result is None


def test_query_with_no_rows_returns_none() -> None:
    """A query that matches nothing is not an answer."""
    result, _ = ask(sales_frame(), ["SELECT item FROM t WHERE item = 'chalk'"])
    assert result is None


def test_mixed_and_missing_values_load_as_one_type() -> None:
    """Numbers become DOUBLE, dates DATE, and a mixed column text, so DuckDB can load them."""
    frame = pd.DataFrame(
        {
            "n": [Decimal("1.5"), None],
            "i": [Decimal("73"), None],
            "d": [datetime.date(2020, 1, 1), None],
            "m": [1, "x"],
        }
    )
    con = duck_tables.build_database(duck_tables.split_tables(frame))
    types = {row[0]: row[1] for row in con.execute("DESCRIBE t").fetchall()}
    assert types["n"] == "DOUBLE"
    assert types["i"] == "BIGINT"
    assert types["d"].startswith("TIMESTAMP") or types["d"] == "DATE"
    assert types["m"] == "VARCHAR"


@pytest.mark.parametrize(
    ("value", "text"),
    [(849.7387, "849.7387"), (852781.0, "852781"), (0.123456, "0.1235"), (15.0, "15")],
)
def test_floats_keep_their_digits_without_exponents(value: float, text: str) -> None:
    """Answers show up to 4 decimals and never switch to scientific notation."""
    assert sql_query.format_value(value) == text


def test_table_answer_puts_the_value_under_the_lead() -> None:
    """The template trims the value and puts it under the fixed lead line."""
    assert query.table_answer(" 42\n") == "Computed from the table:\n\n42"


def test_answer_from_dataset_returns_none_for_table_outside_collection() -> None:
    """A table that is not registered in the collection is never read."""
    settings = Settings(readonly_database_url="postgresql://unused")
    result = query.answer_from_dataset(
        settings=settings,
        llm=ScriptedLLM([]),
        app_conn=FakeConnection(row=None),  # type: ignore[arg-type]
        collection_id=uuid4(),
        table_name="d_missing",
        question="Total?",
    )
    assert result is None


def test_answer_from_dataset_passes_retries_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The table is read read-only and the SQL step gets the configured retries and time limit."""
    captured: dict[str, Any] = {}

    class FakeReadonly:
        """Context manager standing in for the read-only connection."""

        def __enter__(self) -> "FakeReadonly":
            """Return self."""
            return self

        def __exit__(self, *_exc: object) -> None:
            """Nothing to close."""

    monkeypatch.setattr(query, "readonly_connection", lambda settings: FakeReadonly())
    monkeypatch.setattr(query, "load_frame", lambda conn, name: sales_frame())
    monkeypatch.setattr(query, "ask_dataset_sql", lambda **kwargs: captured.update(kwargs))
    settings = Settings(table_query_retries=1, table_sql_timeout_ms=5000)
    query.answer_from_dataset(
        settings=settings,
        llm=None,
        app_conn=FakeConnection(row=(2,)),  # type: ignore[arg-type]
        collection_id=uuid4(),
        table_name="d_sales",
        question="Total?",
        params={"item": "ink"},
    )
    assert captured["retries"] == 1
    assert captured["timeout_ms"] == 5000
    assert captured["params"] == {"item": "ink"}
    assert captured["row_count"] == 2


def test_readonly_connection_sets_read_only_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The table is read over a read-only connection with a statement timeout."""
    captured: dict = {}

    def fake_connect(url: str, **kwargs: object) -> str:
        captured["url"] = url
        captured.update(kwargs)
        return "conn"

    monkeypatch.setattr(query.psycopg, "connect", fake_connect)
    settings = Settings(readonly_database_url="postgresql://reader@db/rag")
    assert query.readonly_connection(settings) == "conn"
    assert captured["url"] == "postgresql://reader@db/rag"
    assert "default_transaction_read_only=on" in captured["options"]
    assert f"statement_timeout={query.STATEMENT_TIMEOUT_MS}" in captured["options"]


def test_parse_nested_cells_turns_list_text_into_lists() -> None:
    """Text cells holding a list literal become lists; other text and numbers stay as they are."""
    frame = pd.DataFrame(
        {
            "visits": ["[{'labs': {'ldl_mg_dL': 154}}]", None],
            "item": ["pen", "[not a literal"],
            "amount": [Decimal("10.50"), Decimal("4.50")],
        }
    )
    parsed = query.parse_nested_cells(frame)
    assert parsed["visits"][0] == [{"labs": {"ldl_mg_dL": 154}}]
    assert parsed["visits"][1] is None
    assert parsed["item"][1] == "[not a literal"
    assert parsed["amount"][0] == Decimal("10.50")


def orders_frame() -> pd.DataFrame:
    """Orders whose items list holds SKUs, but no category."""
    return pd.DataFrame(
        {
            "source_row": [1, 2],
            "status": ["completed", "cancelled"],
            "items": [
                [
                    {"sku": "HL-1", "qty": 2, "unit_price": 10.0},
                    {"sku": "HL-2", "qty": 1, "unit_price": 5.0},
                ],
                [{"sku": "HL-1", "qty": 9, "unit_price": 10.0}],
            ],
        }
    )


def inventory_frame() -> pd.DataFrame:
    """Inventory that maps each SKU to its category."""
    return pd.DataFrame(
        {"source_row": [1, 2], "sku": ["HL-1", "HL-2"], "category": ["Tents", "Packs"]}
    )


def test_several_datasets_are_joined_by_name() -> None:
    """With frames, each dataset keeps its name, child tables get a prefix, and SQL can join."""
    sql = (
        "SELECT inv.category, sum(i.qty * i.unit_price) AS revenue FROM orders o "
        "JOIN orders_items i ON i.source_row = o.source_row JOIN inventory inv ON inv.sku = i.sku "
        "WHERE o.status = 'completed' GROUP BY inv.category ORDER BY revenue DESC LIMIT 1"
    )
    llm = ScriptedLLM([sql])
    frames = {"orders": orders_frame(), "inventory": inventory_frame()}
    result = sql_query.ask_dataset_sql(llm=llm, frames=frames, question="Q?", row_count=2)
    assert result is not None
    assert result.value == {"category": "Tents", "revenue": 20.0}
    assert "Table orders_items (join to orders on source_row):" in llm.prompts[0]
    assert "Table inventory:" in llm.prompts[0]


def test_short_text_columns_list_their_values() -> None:
    """A text column with few distinct values lists them, so SQL can match one exactly."""
    _, llm = ask(patients_frame(), ["SELECT count(*) FROM t"])
    assert "- blood_group (VARCHAR) values: 'AB+', 'O+'" in llm.prompts[0]


def test_prompt_asks_for_exact_values_over_patterns() -> None:
    """The SQL rules warn that a LIKE pattern can match more than the intended value."""
    assert "'%manager%' also matches 'Assistant Manager'" in sql_query.SQL_PROMPT


def test_nested_notes_name_the_fields_inside_cells() -> None:
    """List-of-record, record, and plain-list cells are described by their fields."""
    items = [[{"sku": "HL-1", "qty": 1}], [{"sku": "HL-2", "unit_price": 3.0}]]
    assert query._nested_note(items) == "list of records with fields sku, qty, unit_price"
    assert query._nested_note([{"city": "Bend"}, None]) == "record with fields city"
    assert query._nested_note([["gift"], []]) == "list of values"
    assert query._nested_note(["S01", "S02"]) == ""


def test_answer_from_datasets_needs_every_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """A join over a table missing from the collection returns None without a model call."""
    called = Mock()
    monkeypatch.setattr(query, "ask_dataset_sql", called)
    result = query.answer_from_datasets(
        settings=Settings(),
        llm=Mock(),
        app_conn=FakeConnection(None),
        collection_id=uuid4(),
        tables=[("orders", "d_1"), ("inventory", "d_2")],
        question="Q?",
    )
    assert result is None
    called.assert_not_called()
