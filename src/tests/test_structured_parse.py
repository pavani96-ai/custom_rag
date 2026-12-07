"""Tests for parsing tabular uploads into typed sheets. No database or provider is used."""

import io
import json
from decimal import Decimal

import pandas as pd
import pytest

from app.exception_handling.exceptions import DatasetLimitError
from app.rag.structured.load import dataset_id_for, table_name_for
from app.rag.structured.parse import (
    is_tabular_suffix,
    parse_tabular,
)

LIMIT_ROWS = 1000
LIMIT_COLUMNS = 50


def parse_csv(text: str) -> list:
    """Parse a CSV string with the default limits."""
    return parse_tabular(text.encode("utf-8"), ".csv", LIMIT_ROWS, LIMIT_COLUMNS)


def test_csv_types_and_blank_numeric_cells_become_null() -> None:
    """Numbers stay exact decimals, blanks become NULL, and explicit zeroes are kept."""
    sheet = parse_csv("Amount,Date,Note\n1234.50,2024-01-05,a\n,2024-01-06,\n0,2024-01-07,b\n")[0]
    kinds = {column.name: column.kind for column in sheet.columns}
    assert kinds == {"amount": "numeric", "date": "date", "note": "text"}
    assert [row[0] for row in sheet.rows] == [Decimal("1234.50"), None, Decimal("0")]
    assert sheet.warnings == ["column 'Amount': 1 blank cells stored as NULL."]


def test_text_na_is_kept_as_a_value() -> None:
    """A text cell 'NA' (the ticker of National Instruments) stays text, not a missing value."""
    sheet = parse_csv("Ticker,Note\nNA,null\nAAPL,ok\n")[0]
    assert [row[0] for row in sheet.rows] == ["NA", "AAPL"]
    assert [row[1] for row in sheet.rows] == ["null", "ok"]
    assert sheet.columns[0].nulls == 0


def test_missing_markers_in_a_numeric_column_become_null() -> None:
    """'NA', 'N/A' and 'NaN' in an otherwise numeric column are stored as NULL."""
    sheet = parse_csv("Amount\n1\nNA\nN/A\nNaN\n2\n")[0]
    assert sheet.columns[0].kind == "numeric"
    assert [row[0] for row in sheet.rows] == [Decimal("1"), None, None, None, Decimal("2")]
    assert sheet.columns[0].nulls == 3


def test_thousands_separators_parse_as_numbers() -> None:
    """A value such as 1,234,567.89 is read as a number, not text."""
    sheet = parse_csv('Total\n"1,234,567.89"\n10\n')[0]
    assert sheet.columns[0].kind == "numeric"
    assert sheet.rows[0][0] == Decimal("1234567.89")


def test_mixed_column_stays_text() -> None:
    """A column that mixes words and numbers is stored as text, not coerced."""
    sheet = parse_csv("Code\nA1\n42\n")[0]
    assert sheet.columns[0].kind == "text"
    assert sheet.rows[1][0] == "42"


def test_headers_become_safe_unique_names() -> None:
    """Labels become lowercase identifiers, duplicates are numbered, source_row is reserved."""
    sheet = parse_csv("Sales Amount,Sales Amount,2024 Total,source_row\n1,2,3,4\n")[0]
    names = [column.name for column in sheet.columns]
    assert names == ["sales_amount", "sales_amount_1", "c_2024_total", "source_row_2"]
    assert [column.label for column in sheet.columns][0] == "Sales Amount"


def test_json_array_of_objects_is_flattened() -> None:
    """A JSON array of objects becomes one row per object, with nested keys flattened."""
    payload = [{"item": "pen", "price": 2, "stock": {"count": 5}}, {"item": "ink", "price": None}]
    sheet = parse_tabular(json.dumps(payload).encode(), ".json", LIMIT_ROWS, LIMIT_COLUMNS)[0]
    names = [column.name for column in sheet.columns]
    assert "stock_count" in names
    assert sheet.rows[0][names.index("price")] == Decimal("2")
    assert sheet.rows[1][names.index("price")] is None


def test_json_that_is_not_an_array_of_objects_is_rejected() -> None:
    """A JSON object at the top level is refused instead of guessed at."""
    with pytest.raises(ValueError, match="array of objects"):
        parse_tabular(b'{"a": 1}', ".json", LIMIT_ROWS, LIMIT_COLUMNS)


def test_xlsx_every_sheet_is_parsed() -> None:
    """Each worksheet in an XLSX file becomes its own sheet with its own name."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"qty": [1, 2]}).to_excel(writer, sheet_name="Jan", index=False)
        pd.DataFrame({"qty": [3]}).to_excel(writer, sheet_name="Feb", index=False)
    sheets = parse_tabular(buffer.getvalue(), ".xlsx", LIMIT_ROWS, LIMIT_COLUMNS)
    assert [sheet.name for sheet in sheets] == ["Jan", "Feb"]
    assert sheets[0].rows == [(Decimal("1"),), (Decimal("2"),)]


def test_empty_sheet_is_skipped_with_a_warning() -> None:
    """A header-only file stores no table and says why."""
    sheet = parse_csv("a,b\n")[0]
    assert sheet.columns == []
    assert "has no rows" in sheet.warnings[0]


def test_row_limit_fails_instead_of_truncating() -> None:
    """Going over the row limit raises, so no rows are silently dropped."""
    text = "n\n" + "\n".join(str(i) for i in range(6)) + "\n"
    with pytest.raises(DatasetLimitError, match="limit is 5"):
        parse_tabular(text.encode(), ".csv", 5, LIMIT_COLUMNS)


def test_column_limit_fails_instead_of_truncating() -> None:
    """Going over the column limit raises as well."""
    with pytest.raises(DatasetLimitError, match="columns"):
        parse_tabular(b"a,b,c\n1,2,3\n", ".csv", LIMIT_ROWS, 2)


def test_dataset_table_name_is_stable_and_safe() -> None:
    """The same document and sheet always map to the same identifier-safe table name."""
    first = table_name_for(dataset_id_for("doc-1", "Jan"))
    assert first == table_name_for(dataset_id_for("doc-1", "Jan"))
    assert first != table_name_for(dataset_id_for("doc-1", "Feb"))
    assert first.startswith("d_") and first[2:].isalnum()


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [(".csv", True), (".XLSX", True), (".json", True), (".pdf", False), (".txt", False)],
)
def test_tabular_suffixes(suffix: str, expected: bool) -> None:
    """Only spreadsheet, CSV, and JSON suffixes are treated as tabular."""
    assert is_tabular_suffix(suffix) is expected
