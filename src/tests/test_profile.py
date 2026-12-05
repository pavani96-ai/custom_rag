"""Tests for the exact table profile used by summary questions. No database is touched."""

from datetime import date
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from app.config.settings import get_settings
from app.rag.structured import profile
from app.rag.structured.profile import StoredColumn, StoredTable


class FakeCursor:
    """Returns scripted results in order and records every query it runs."""

    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.queries: list[Any] = []
        self.current: Any = None

    def __enter__(self) -> "FakeCursor":
        """Return the cursor itself."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Nothing to close."""

    def execute(self, query: Any, params: tuple | None = None) -> None:
        """Record the query and move to the next scripted result."""
        self.queries.append(query)
        self.current = self.results.pop(0) if self.results else []

    def fetchall(self) -> list[Any]:
        """Return the current scripted rows."""
        return self.current

    def fetchone(self) -> Any:
        """Return the current scripted row."""
        return self.current


class FakeConn:
    """Stands in for the app connection and hands out one FakeCursor."""

    def __init__(self, results: list[Any]) -> None:
        self.cur = FakeCursor(results)

    def cursor(self) -> FakeCursor:
        """Return the cursor with the scripted results."""
        return self.cur


def test_row_count_and_value_counts_are_exact() -> None:
    """The row count comes from count(*), and each low-cardinality value is counted."""
    table = StoredTable("d_a", "data", [StoredColumn("diagnosis", "text")])
    cur = FakeCursor([(4, 4, 2), [("M", 3), ("B", 1)]])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "Sheet data: 4 rows, 1 columns." in text
    assert "- diagnosis: M 3, B 1 (4 non-empty, 0 empty)" in text
    assert len(cur.queries) == 2


def test_numeric_column_gives_range_sum_and_mean() -> None:
    """A numeric column with many values gets min, max, sum and mean, and no value counts."""
    table = StoredTable("d_a", "people", [StoredColumn("age", "numeric")])
    cur = FakeCursor([(20, 20, 20, Decimal(1), Decimal(20), Decimal(210), Decimal("10.5"))])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "- age: min 1, max 20, sum 210, mean 10.50, 0 empty" in text
    assert len(cur.queries) == 1


def test_date_column_gives_its_range() -> None:
    """A date column with many values reports its first and last date."""
    table = StoredTable("d_a", "orders", [StoredColumn("order_date", "date")])
    cur = FakeCursor([(30, 29, 29, date(2025, 1, 1), date(2025, 3, 1))])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "- order_date: dates from 2025-01-01 to 2025-03-01, 1 empty" in text


def test_list_cells_are_counted_from_the_child_table() -> None:
    """A nested column reports its child-table item count and its empty cells."""
    table = StoredTable("d_a", "records", [StoredColumn("visits", "text", nested_items=3)])
    cur = FakeCursor([(3, 1)])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "- visits: lists or records, 3 items in total, 1 empty" in text


def test_empty_cells_are_counted() -> None:
    """Missing values are counted as empty, not as a value."""
    table = StoredTable("d_a", "sales", [StoredColumn("region", "text")])
    cur = FakeCursor([(3, 2, 1), [("Asia", 2)]])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "- region: Asia 2 (2 non-empty, 1 empty)" in text


def test_many_text_values_give_a_distinct_count() -> None:
    """A text column with more distinct values than the cap reports only how many there are."""
    table = StoredTable("d_a", "people", [StoredColumn("name", "text")])
    cur = FakeCursor([(50, 50, 48)])
    text = profile.profile_table(cur, table)  # type: ignore[arg-type]
    assert "- name: 48 distinct values, 0 empty" in text


def test_profile_is_one_aggregate_query_not_a_full_read() -> None:
    """The stats query aggregates in PostgreSQL; it never selects every row."""
    columns = [StoredColumn("age", "numeric"), StoredColumn("name", "text")]
    cur = FakeCursor([(50, 50, 40, 1, 90, 2000, 40, 50, 48)])
    profile.profile_table(cur, StoredTable("d_a", "people", columns))  # type: ignore[arg-type]
    rendered = repr(cur.queries[0])
    assert "count(*)" in rendered and "avg(" in rendered and "count(DISTINCT " in rendered
    assert "SELECT *" not in rendered


def test_columns_over_the_cap_are_not_described() -> None:
    """Only the first MAX_PROFILE_COLUMNS columns get a line; the rest are counted."""
    columns = [StoredColumn(f"c{i}", "text") for i in range(profile.MAX_PROFILE_COLUMNS + 2)]
    stats = [100] + [100, 50] * profile.MAX_PROFILE_COLUMNS
    cur = FakeCursor([tuple(stats)])
    text = profile.profile_table(cur, StoredTable("d_a", "wide", columns))  # type: ignore
    assert "... 2 more columns not described." in text
    assert f"{len(columns)} columns." in text


def test_document_without_tables_gives_no_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """No stored sheets means an empty profile and no read-only connection."""

    def no_connection(settings: Any) -> None:
        raise AssertionError("must not open a read-only connection")

    monkeypatch.setattr(profile, "readonly_connection", no_connection)
    conn = FakeConn([[]])
    text = profile.profile_document(get_settings(), conn, uuid4(), "doc-1")  # type: ignore
    assert text == ""


def test_document_tables_reads_columns_and_nested_items() -> None:
    """Each stored sheet comes back in order with its typed columns and child item counts."""
    columns = [{"name": "visits", "type": "text"}, {"name": "age", "type": "numeric"}]
    conn = FakeConn([[("d_aaa", "Jan", columns, {"visits": 7}), ("d_bbb", "Feb", [], {})]])
    tables = profile.document_tables(conn, uuid4(), "doc-1")  # type: ignore
    assert [t.table_name for t in tables] == ["d_aaa", "d_bbb"]
    assert tables[0].columns == [
        StoredColumn("visits", "text", 7),
        StoredColumn("age", "numeric", None),
    ]
