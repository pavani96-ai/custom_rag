"""Tests for the deterministic eval checks: values, not-found answers, routes, and summaries."""

import pytest

from app.utils.eval_checks import (
    check_answer,
    numbers_in,
    route_correct,
    says_not_found,
    summarize_checks,
    value_present,
    values_score,
)

PHRASES = ["do not provide enough evidence", "not found"]


def test_numbers_in_reads_commas_and_decimals() -> None:
    """Numbers with thousands separators and decimals are read as numbers."""
    assert numbers_in("Revenue was $27,729.55 from 3 stores.") == [27729.55, 3.0]


@pytest.mark.parametrize(
    ("expected", "answer", "present"),
    [
        ("3", "3 orders were cancelled.", True), ("3", "Orders in 2026 were 13.", False),
        ("27729.55", "Computed from the table:\n\n27729.5500", True),
        ("25,000", "Above $25000.", True), ("15%", "A 15% restocking fee.", True),
        ("2-year", "Packs have a 2 years warranty.", True),
        ("SUP-B", "Supplier sup-b is on hold.", True),
        ("Rowan Ellery", "The manager is Rowan Ellery.", True),
        ("2026-10-20", "The count is on 2026-10-21.", False),
    ],
)
def test_value_present(expected: str, answer: str, present: bool) -> None:
    """Numbers match as numbers within tolerance; text matches ignoring case and hyphens."""
    assert value_present(expected, answer) is present


def test_values_score_is_the_share_found() -> None:
    """The score is the share of expected values in the answer; no values means no score."""
    assert values_score(["S01", "9:00", "21:00"], "S01 opens 9:00-20:00") == pytest.approx(2 / 3)
    assert values_score([], "anything") is None


def test_says_not_found_ignores_case() -> None:
    """Any listed phrase, in any case, counts as a not-found answer."""
    assert says_not_found("The retrieved passages DO NOT PROVIDE ENOUGH EVIDENCE.", PHRASES)
    assert not says_not_found("The warranty is 2 years.", PHRASES)


@pytest.mark.parametrize(
    ("expected", "actual", "result"),
    [
        ("sql", "sql", True), ("sql", "multistep", False), ("hybrid|multistep", "multistep", True),
        ("any", "hybrid", None),
    ],
)
def test_route_correct(expected: str, actual: str, result: bool | None) -> None:
    """Routes match exactly, a|b accepts either, and any is not counted."""
    assert route_correct(expected, actual) is result


def test_check_answer_needs_every_value_and_no_not_found() -> None:
    """A normal question passes only with every value and without a not-found answer."""
    sample = {"kind": "table", "expected_route": "sql", "expected_values": ["9"]}
    assert check_answer(sample, "9 orders were refunded.", "sql", PHRASES)["passed"] is True
    assert check_answer(sample, "8 orders.", "sql", PHRASES)["passed"] is False
    wrong_route = check_answer(sample, "9 orders.", "hybrid", PHRASES)
    assert wrong_route["route_correct"] is False


def test_not_found_question_passes_only_when_the_answer_says_so() -> None:
    """A question the data cannot answer passes when the answer says it was not found."""
    sample = {"kind": "not_found", "expected_route": "any", "expected_values": []}
    assert check_answer(sample, "Information not found.", "hybrid", PHRASES)["passed"] is True
    assert check_answer(sample, "Kayaks have 5 years.", "hybrid", PHRASES)["passed"] is False


def test_summarize_checks_by_kind() -> None:
    """The summary gives pass rate, route accuracy, errors, and mean time, overall and per kind."""
    rows = [
        {
            "kind": "table", "seconds": 2.0, "error": None,
            "checks": {"passed": True, "route_correct": True},
        },
        {
            "kind": "table", "seconds": 4.0, "error": "timeout",
            "checks": {"passed": False, "route_correct": False},
        },
        {
            "kind": "not_found", "seconds": 1.0, "error": None,
            "checks": {"passed": True, "route_correct": None},
        },
    ]
    summary = summarize_checks(rows)
    assert summary["by_kind"]["table"] == {
        "count": 2, "pass_rate": 0.5, "route_accuracy": 0.5, "errors": 1, "mean_seconds": 3.0,
    }
    assert summary["overall"]["route_accuracy"] == 0.5
    assert summary["by_kind"]["not_found"]["route_accuracy"] is None


@pytest.mark.parametrize(
    "answer",
    [
        "The count is on 2026-10-20.", "Inventory Count: October 20, 2026", "on Oct. 20th, 2026",
        "on 20 October 2026",
    ],
)
def test_iso_dates_match_any_common_format(answer: str) -> None:
    """An expected YYYY-MM-DD date matches the same date written with a month name."""
    assert value_present("2026-10-20", answer) is True


def test_a_different_date_does_not_match() -> None:
    """A nearby date in another format is still a different date."""
    assert value_present("2026-10-20", "October 21, 2026") is False
