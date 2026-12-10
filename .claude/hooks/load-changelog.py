#!/usr/bin/env python3
"""Print CHANGELOG.md into the session context at session start.

Runs as a SessionStart hook. Anything printed to stdout is added to Claude's context.
Output is capped so a long changelog cannot flood the context. Always exits 0 so a
missing file never blocks the session.
"""

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
CHANGELOG = PROJECT_DIR / "CHANGELOG.md"
MAX_CHARS = 12000


def read_changelog() -> str:
    """Return the changelog text, trimmed to MAX_CHARS, or an empty string."""
    if not CHANGELOG.is_file():
        return ""
    text = CHANGELOG.read_text(encoding="utf-8")
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS] + "\n[truncated: see ARCHIVE.md for older entries]"


def main() -> int:
    """Emit the changelog as session context."""
    try:
        text = read_changelog()
    except OSError as error:
        print(f"changelog load failed: {error}", file=sys.stderr)
        return 0
    if text:
        print("## CHANGELOG.md (current project state)\n")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
