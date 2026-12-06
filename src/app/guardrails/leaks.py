"""Patterns for text that must never reach a user: internal names, roles, and credentials."""

import re

LEAK_PATTERNS = (
    re.compile(r"\bds\.[a-z_0-9]+", re.I),
    re.compile(r"\brag_c_[0-9a-f]{8,}", re.I),
    re.compile(r"\bd_[0-9a-f]{16,}", re.I),
    re.compile(r"postgres(ql)?://", re.I),
    re.compile(r"\b(sk|pk)-lf-[a-z0-9-]+", re.I),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-or-[a-z0-9-]+", re.I),
)


def has_leak(text: str) -> bool:
    """Return True when the text names an internal table, role, connection, or key."""
    return any(pattern.search(text) for pattern in LEAK_PATTERNS)
