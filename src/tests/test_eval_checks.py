"""Tests for the deterministic eval checks: values, dates, and not-found answers."""

import pytest

from app.utils.eval_answers import (
    numbers_in,
    says_not_found,
    value_present,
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


def test_says_not_found_ignores_case() -> None:
    """Any listed phrase, in any case, counts as a not-found answer."""
    assert says_not_found("The retrieved passages DO NOT PROVIDE ENOUGH EVIDENCE.", PHRASES)
    assert not says_not_found("The warranty is 2 years.", PHRASES)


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
