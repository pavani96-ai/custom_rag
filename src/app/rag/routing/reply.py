"""Read a plain-text model reply that lists one item per line."""

import re

_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def reply_lines(reply: str, limit: int) -> list[str]:
    """Return up to limit non-empty lines, with list numbers and bullets removed."""
    lines = [_BULLET.sub("", line).strip() for line in reply.splitlines()]
    return [line for line in lines if line][:limit]
