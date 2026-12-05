"""Compare the result of the SQL our workflow ran with the result of a golden SQL query.

Results are compared, not query text: two different queries that return the same rows match.
Cells are normalized first (numbers rounded to 2 places, text case-folded, a month written as
its first day equals the month), and rows are compared as a multiset, so row order does not
matter. Column names and order do not matter either. The workflow may return extra columns
(for example a count next to the asked-for name); it matches when some of its columns equal the
golden columns row for row. Missing rows, extra rows, and changed units (0.31 vs 31) fail.
"""

import datetime
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from typing import Any

DECIMALS = 2
FIRST_OF_MONTH = re.compile(r"^(\d{4}-\d{2})-01(?:[T ]00:00(?::00(?:\.0+)?)?(?:[+-]00:?00|Z)?)?$")
NUMBER_TEXT = re.compile(r"^-?\d[\d,]*(?:\.\d+)?$")
ISO_DATETIME = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ]00:00(?::00(?:\.0+)?)?(?:[+-]00:?00|Z)?$")
Row = tuple[Any, ...]


@dataclass(frozen=True)
class MatchResult:
    """Whether the results match, whether they match without extra columns, and why not."""

    match: bool
    exact: bool
    detail: str


def normalize_cell(value: Any) -> Any:
    """Return a cell in a form where equal values compare equal."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        return round(float(value), DECIMALS) + 0.0
    if isinstance(value, (datetime.date, datetime.datetime)):
        return _date_text(value.isoformat())
    if isinstance(value, str):
        return _text(value)
    return _text(str(value))


def normalize_rows(rows: Sequence[Sequence[Any]]) -> list[Row]:
    """Normalize every cell of every row."""
    return [tuple(normalize_cell(cell) for cell in row) for row in rows]


def compare_results(
    gold_rows: Sequence[Sequence[Any]], got_rows: Sequence[Sequence[Any]]
) -> MatchResult:
    """Compare the golden result with the workflow's result."""
    gold = normalize_rows(gold_rows)
    got = normalize_rows(got_rows)
    if len(gold) != len(got):
        return MatchResult(False, False, f"expected {len(gold)} rows, got {len(got)}")
    if not gold:
        return MatchResult(True, True, "both results are empty")
    gold_width, got_width = len(gold[0]), len(got[0])
    if got_width < gold_width:
        return MatchResult(False, False, f"expected {gold_width} columns, got {got_width}")
    if not _has_column_mapping(gold, got):
        return MatchResult(False, False, "values differ")
    exact = got_width == gold_width
    detail = "same rows" if exact else f"same rows, plus {got_width - gold_width} extra columns"
    return MatchResult(True, exact, detail)


def _has_column_mapping(gold: list[Row], got: list[Row]) -> bool:
    """True when distinct columns of got, one per golden column, hold exactly the golden rows."""
    candidates = [_matching_columns(gold, got, index) for index in range(len(gold[0]))]
    target = Counter(gold)
    for choice in product(*candidates):
        if len(set(choice)) != len(choice):
            continue
        if Counter(tuple(row[index] for index in choice) for row in got) == target:
            return True
    return False


def _matching_columns(gold: list[Row], got: list[Row], gold_index: int) -> list[int]:
    """Columns of got whose values, as a multiset, equal one golden column's values."""
    wanted = Counter(row[gold_index] for row in gold)
    return [
        index
        for index in range(len(got[0]))
        if Counter(row[index] for row in got) == wanted
    ]


def _text(value: str) -> Any:
    """Normalize text: a number written as text is a number; dates lose a midnight time."""
    stripped = value.strip()
    if NUMBER_TEXT.match(stripped):
        return round(float(stripped.replace(",", "")), DECIMALS) + 0.0
    return _date_text(stripped).casefold()


def _date_text(text: str) -> str:
    """Write a first-of-month date as its month, and a midnight datetime as its date."""
    if month := FIRST_OF_MONTH.match(text):
        return month.group(1)
    if day := ISO_DATETIME.match(text):
        return day.group(1)
    return text
