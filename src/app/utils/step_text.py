"""Text helpers for plan step questions: {name} placeholders and plan table-number phrases."""

import re

PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
# "in table 2", "(of Table 1)": the plan's table numbers mean nothing to the SQL writer, which
# sees its table as t and answers NOT_FOUND for a table it cannot see.
TABLE_NUMBER_PHRASE = re.compile(
    r"\s*\(?\b(?:in|of|from|for|within)\s+(?:the\s+)?table\s*#?\d+\b\)?", re.IGNORECASE
)


def placeholder_names(question: str) -> set[str]:
    """Return the names of the {name} placeholders in a step question."""
    return set(PLACEHOLDER.findall(question))


def fill_question(question: str, values: dict[str, str]) -> str:
    """Replace each {name} placeholder with its text; unknown names stay as they are."""
    return PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), question)


def strip_table_numbers(question: str) -> str:
    """Return the question without phrases that point at a plan table number."""
    return TABLE_NUMBER_PHRASE.sub("", question).strip()
