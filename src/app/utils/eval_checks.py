"""Deterministic checks for labeled eval questions: route, expected values, and not-found answers.

These run without any model call, so they work for table answers that Ragas cannot judge (a table
answer has no retrieved passages), and they are cheap enough to run on every eval.
"""

import datetime
import re
from typing import Any

NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# "October 20, 2026" and "20 October 2026", with full or short month names.
MONTH_FIRST = re.compile(rf"\b({MONTHS})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS})\.?,?\s+(\d{{4}})\b", re.I)
# Two numbers match when they differ by at most this much, or by this share of the expected value.
ABSOLUTE_TOLERANCE = 0.01
RELATIVE_TOLERANCE = 0.001
ANY_ROUTE = "any"


def numbers_in(text: str) -> list[float]:
    """Return every number written in the text, reading 25,000 as 25000."""
    found = []
    for match in NUMBER_PATTERN.findall(text):
        try:
            found.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return found


def as_number(value: str) -> float | None:
    """Return the value as a number when it is one (allowing $, %, and commas), else None."""
    cleaned = value.strip().replace(",", "").removeprefix("$").removesuffix("%")
    try:
        return float(cleaned)
    except ValueError:
        return None


def close(expected: float, actual: float) -> bool:
    """True when two numbers are equal within the absolute or relative tolerance."""
    gap = abs(expected - actual)
    return gap <= ABSOLUTE_TOLERANCE or gap <= abs(expected) * RELATIVE_TOLERANCE


def value_present(expected: str, answer: str) -> bool:
    """True when the answer contains the expected value.

    A date written as YYYY-MM-DD matches the same date in any common format (October 20, 2026).
    A number must appear as a number (so 3 does not match inside 2026); anything else must appear
    as text, ignoring case and treating hyphens as spaces (2-year matches 2 years).
    """
    if ISO_DATE.fullmatch(expected.strip()):
        return expected.strip() in dates_in(answer)
    number = as_number(expected)
    if number is None:
        return _plain(expected) in _plain(answer)
    return any(close(number, found) for found in numbers_in(answer))


def dates_in(text: str) -> set[str]:
    """Return every date written in the text, as YYYY-MM-DD."""
    found = set(ISO_DATE.findall(text))
    for month, day, year in MONTH_FIRST.findall(text):
        found.update(_iso_date(year, month, day))
    for day, month, year in DAY_FIRST.findall(text):
        found.update(_iso_date(year, month, day))
    return found


def _iso_date(year: str, month: str, day: str) -> list[str]:
    """Return the date as YYYY-MM-DD in a list, or an empty list when it is not a real date."""
    name = month[:3].title()
    try:
        parsed = datetime.datetime.strptime(f"{year} {name} {int(day)}", "%Y %b %d")
    except ValueError:
        return []
    return [parsed.date().isoformat()]


def _plain(text: str) -> str:
    """Lowercase the text and read hyphens as spaces, for text comparisons."""
    return text.strip().lower().replace("-", " ")


def values_score(expected: list[str], answer: str) -> float | None:
    """Return the share of expected values found in the answer, or None when none are expected."""
    if not expected:
        return None
    return sum(value_present(value, answer) for value in expected) / len(expected)


def says_not_found(answer: str, phrases: list[str]) -> bool:
    """True when the answer says the information is missing, using any of the given phrases."""
    text = answer.lower()
    return any(phrase.lower() in text for phrase in phrases)


def route_correct(expected: str, actual: str | None) -> bool | None:
    """Compare routes. None when any route is acceptable; several routes are written a|b."""
    if expected == ANY_ROUTE:
        return None
    return actual in expected.split("|")


def check_answer(
    sample: dict[str, Any], answer: str, route: str | None, phrases: list[str]
) -> dict[str, Any]:
    """Run every deterministic check for one labeled sample and return the results."""
    found = values_score(sample.get("expected_values") or [], answer)
    not_found = says_not_found(answer, phrases)
    if sample["kind"] == "not_found":
        passed = not_found
    else:
        passed = found == 1.0 and not not_found
    return {
        "route_correct": route_correct(sample["expected_route"], route),
        "values_found": found,
        "says_not_found": not_found,
        "passed": passed,
    }


def share(values: list[bool | None]) -> float | None:
    """Return the share of True among the values that are not None, or None when none count."""
    counted = [value for value in values if value is not None]
    return sum(counted) / len(counted) if counted else None


def summarize_checks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize checks overall and per kind: pass rate, route accuracy, and mean seconds."""
    kinds = sorted({row["kind"] for row in rows})
    return {
        "overall": _group_summary(rows),
        "by_kind": {kind: _group_summary([r for r in rows if r["kind"] == kind]) for kind in kinds},
    }


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one group of checked rows."""
    seconds = [row["seconds"] for row in rows if row.get("seconds") is not None]
    return {
        "count": len(rows),
        "pass_rate": share([row["checks"]["passed"] for row in rows]),
        "route_accuracy": share([row["checks"]["route_correct"] for row in rows]),
        "errors": sum(1 for row in rows if row.get("error")),
        "mean_seconds": round(sum(seconds) / len(seconds), 2) if seconds else None,
    }
