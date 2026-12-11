"""Tests for parsing tabular uploads into typed sheets. No database or provider is used."""

from decimal import Decimal

import pytest

from app.exception_handling.exceptions import DatasetLimitError
from app.rag.structured import table_ingest

LIMIT_ROWS = 1000
LIMIT_COLUMNS = 50


def parse_csv(text: str) -> list:
    """Parse a CSV string with the default limits."""
    return table_ingest.parse_tabular(text.encode("utf-8"), ".csv", LIMIT_ROWS, LIMIT_COLUMNS)


def test_csv_types_and_blank_numeric_cells_become_null() -> None:
    """Numbers stay exact decimals, blanks become NULL, and explicit zeroes are kept."""
    sheet = parse_csv("Amount,Date,Note\n1234.50,2024-01-05,a\n,2024-01-06,\n0,2024-01-07,b\n")[0]
    kinds = {column.name: column.kind for column in sheet.columns}
    assert kinds == {"amount": "numeric", "date": "date", "note": "text"}
    assert [row[0] for row in sheet.rows] == [Decimal("1234.50"), None, Decimal("0")]
    assert sheet.warnings == ["column 'Amount': 1 blank cells stored as NULL."]


def test_json_that_is_not_an_array_of_objects_is_rejected() -> None:
    """A JSON object at the top level is refused instead of guessed at."""
    with pytest.raises(ValueError, match="array of objects"):
        table_ingest.parse_tabular(b'{"a": 1}', ".json", LIMIT_ROWS, LIMIT_COLUMNS)


def test_row_limit_fails_instead_of_truncating() -> None:
    """Going over the row limit raises, so no rows are silently dropped."""
    text = "n\n" + "\n".join(str(i) for i in range(6)) + "\n"
    with pytest.raises(DatasetLimitError, match="limit is 5"):
        table_ingest.parse_tabular(text.encode(), ".csv", 5, LIMIT_COLUMNS)
