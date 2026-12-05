"""Tests for the exact table profile used by summary questions. No database is touched."""

from typing import Any
from uuid import uuid4

import pandas as pd
import pytest

from app.config.settings import get_settings
from app.rag.structured import profile


class FakeCursor:
    """Returns scripted rows for the one query the profile makes."""

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        self.rows = rows

    def __enter__(self) -> "FakeCursor":
        """Return the cursor itself."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Nothing to close."""

    def execute(self, query: str, params: tuple) -> None:
        """Accept the query; the rows are fixed."""

    def fetchall(self) -> list[tuple[str, str]]:
        """Return the scripted rows."""
        return self.rows


class FakeConn:
    """Stands in for the app connection and hands out a FakeCursor."""

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        self.rows = rows

    def cursor(self) -> FakeCursor:
        """Return a cursor with the scripted rows."""
        return FakeCursor(self.rows)


def test_row_count_and_value_counts_are_exact() -> None:
    """The row count is the frame length, and each low-cardinality value is counted."""
    frame = pd.DataFrame({"diagnosis": ["M", "B", "M", "M"], "source_row": [1, 2, 3, 4]})
    text = profile.profile_frame("data", frame)
    assert "Sheet data: 4 rows, 1 columns." in text
    assert "- diagnosis: M 3, B 1 (4 non-empty, 0 empty)" in text
    assert "source_row" not in text


def test_numeric_column_gives_range_sum_and_mean() -> None:
    """A column with many values gets min, max, sum and mean."""
    frame = pd.DataFrame({"age": list(range(1, 21))})
    text = profile.profile_frame("people", frame)
    assert "- age: min 1, max 20, sum 210, mean 10.50, 0 empty" in text


def test_list_cells_are_counted_as_items() -> None:
    """A list or record column reports its total item count, not unhashable values."""
    frame = pd.DataFrame({"visits": [[{"a": 1}, {"a": 2}], [{"a": 3}], None]})
    text = profile.profile_frame("records", frame)
    assert "- visits: lists or records, 3 items in total, 1 empty" in text


def test_empty_cells_are_counted() -> None:
    """Missing values are counted as empty, not as a value."""
    frame = pd.DataFrame({"region": ["Asia", None, "Asia"]})
    text = profile.profile_frame("sales", frame)
    assert "- region: Asia 2 (2 non-empty, 1 empty)" in text


def test_document_without_tables_gives_no_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """No stored sheets means an empty profile and no read-only connection."""

    def no_connection(settings: Any) -> None:
        raise AssertionError("must not open a read-only connection")

    monkeypatch.setattr(profile, "readonly_connection", no_connection)
    text = profile.profile_document(get_settings(), FakeConn([]), uuid4(), "doc-1")  # type: ignore
    assert text == ""


def test_document_tables_lists_sheets_in_order() -> None:
    """Each stored sheet of the document is returned with its table name."""
    conn = FakeConn([("d_aaa", "Jan"), ("d_bbb", "Feb")])
    tables = profile.document_tables(conn, uuid4(), "doc-1")  # type: ignore
    assert tables == [("d_aaa", "Jan"), ("d_bbb", "Feb")]
