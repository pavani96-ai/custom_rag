"""Mask personal data and pasted secrets in a question before anything else sees it.

Shared by the RAG routes and the QueryMesh gateway (owner, 2026-12-11), so the placeholder
(`[EMAIL]`) is what the models, the search, the answer cache, the conversation history, the
checkpoints, and Langfuse receive. Only the kinds and counts are logged, never the text.

Deterministic patterns (no model, no new dependency): email addresses, card numbers (checked
with the Luhn rule so a long number is not masked by accident), US social security numbers,
phone numbers, IPv4 addresses, and the keys and tokens people paste by mistake. Names and street
addresses are NOT detected. arXiv IDs, years, and dates do not match any pattern.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PiiKind:
    """One kind of personal data: its name, its pattern, its stand-in, and an optional check."""

    name: str
    pattern: re.Pattern[str]
    placeholder: str
    valid: Callable[[str], bool] = lambda text: True


def luhn_ok(text: str) -> bool:
    """True when the digits in the text pass the Luhn check of a card number (13 to 19 digits)."""
    digits = [int(char) for char in text if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = sum(
        sum(divmod(digit * 2, 10)) if index % 2 else digit
        for index, digit in enumerate(reversed(digits))
    )
    return total % 10 == 0


def ipv4_ok(text: str) -> bool:
    """True when every part of the dotted number is at most 255."""
    return all(int(part) <= 255 for part in text.split("."))


# Longest and most specific first, so a card number is not read as a phone number.
PII_KINDS: tuple[PiiKind, ...] = (
    PiiKind(
        "secret",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"
            r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
        ),
        "[SECRET]",
    ),
    PiiKind("email", re.compile(r"[\w.%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    PiiKind("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    PiiKind("card", re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), "[CARD]", luhn_ok),
    PiiKind(
        "phone",
        re.compile(
            r"(?<![\w.])(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)[ -]?|\d{3}[ -.])\d{3}[ -.]\d{4}(?!\w)"
            r"|(?<![\w.])\+\d[\d ]{8,16}\d(?!\w)"
        ),
        "[PHONE]",
    ),
    PiiKind("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]", ipv4_ok),
)

def mask_kind(text: str, kind: PiiKind) -> tuple[str, int]:
    """Replace each match of the kind that passes its check; return the text and the count."""
    count = 0

    def replace(match: re.Match[str]) -> str:
        """Return the placeholder for a real match, or the matched text when the check fails."""
        nonlocal count
        if not kind.valid(match.group(0)):
            return match.group(0)
        count += 1
        return kind.placeholder

    return kind.pattern.sub(replace, text), count


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Return the text with each personal item replaced, and how many of each kind were found."""
    found: dict[str, int] = {}
    for kind in PII_KINDS:
        text, count = mask_kind(text, kind)
        if count:
            found[kind.name] = count
    return text, found
