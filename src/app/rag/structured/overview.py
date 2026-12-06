"""Short searchable text for large spreadsheets, used instead of chunking every row.

Docling turns a spreadsheet into one table and chunks it row by row, which takes minutes per
thousand rows and gigabytes of memory. Large sheets are answered by SQL anyway, so search only
needs to find the file: one overview per sheet with its size, columns, and first rows.
"""

from typing import Any

from app.rag.structured.parse import Sheet

OVERVIEW_SAMPLE_ROWS = 20


def sheet_overview(sheet: Sheet) -> str:
    """Describe one sheet: row and column counts, each column with its type, and sample rows."""
    lines = [
        f"Table sheet {sheet.name}: {len(sheet.rows)} rows, {len(sheet.columns)} columns.",
        "Columns: " + "; ".join(_column_text(column) for column in sheet.columns) + ".",
        f"First {min(OVERVIEW_SAMPLE_ROWS, len(sheet.rows))} rows:",
    ]
    lines.extend(_row_text(sheet, row) for row in sheet.rows[:OVERVIEW_SAMPLE_ROWS])
    return "\n".join(lines)


def _column_text(column: Any) -> str:
    """Name one column with its header, type, and listed values when it has few."""
    text = f"{column.label} ({column.kind}"
    if column.values:
        text += ", values: " + ", ".join(column.values)
    return text + ")"


def _row_text(sheet: Sheet, row: tuple[Any, ...]) -> str:
    """Write one row as header=value pairs, leaving out empty cells."""
    pairs = [
        f"{column.label}={value}"
        for column, value in zip(sheet.columns, row, strict=False)
        if value is not None and value != ""
    ]
    return "; ".join(pairs)
