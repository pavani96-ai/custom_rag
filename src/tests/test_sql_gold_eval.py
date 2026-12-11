"""Golden-SQL eval: result comparison, SQL capture, /ask include_sql, and scoring. No services."""

from decimal import Decimal
from typing import Any

from app.utils.eval_sql import compare_results


def test_same_rows_in_another_order_and_type_match() -> None:
    """Row order, column order, Decimal vs float, and rounding beyond 2 places do not matter."""
    gold = [["Online", 411], ["Phone", 406]]
    got = [[Decimal("406"), "phone"], [411.0, "Online"]]
    result = compare_results(gold, got)
    assert (result.match, result.exact) == (True, True)
    assert compare_results([[15.27]], [[Decimal("15.2687051")]]).match


DIFFERENT_RESULTS_DO_NOT_MATCH_CASES = [
        ([[31.55]], [[0.3155]], "values differ"),
        ([["Laptop"]], [["Laptop"], ["Tablet"]], "expected 1 rows, got 2"),
        ([["South", 195663.08]], [[195663.08]], "expected 2 columns, got 1"),
        ([[1]], [], "expected 1 rows, got 0"),
    ]


def test_different_results_do_not_match() -> None:
    """Changed units, extra or missing rows, and missing columns fail with a reason."""
    for gold, got, reason in DIFFERENT_RESULTS_DO_NOT_MATCH_CASES:
        result = compare_results(gold, got)
        assert not result.match
        assert result.detail == reason


def _answer(rows: list | None, route: str = "sql") -> dict[str, Any]:
    """An /ask JSON answer with one table query, or none."""
    queries = (
        []
        if rows is None
        else [
            {"sql": "SELECT 0", "columns": ["a"], "rows": [[0]]},
            {"sql": "SELECT last", "columns": ["product", "units"], "rows": rows},
        ]
    )
    return {"answer": "x", "route": route, "executed_sql": queries}
