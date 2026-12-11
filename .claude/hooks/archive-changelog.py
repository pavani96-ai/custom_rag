#!/usr/bin/env python3
"""Move old dated entries from CHANGELOG.md to ARCHIVE.md.

Runs as a SessionEnd hook. A dated section ("## YYYY-MM-DD") older than RETENTION_DAYS
moves to the archive. Other sections (standing state, how-to notes) stay in the changelog.
Sections already present in the archive are not copied again. Always exits 0.
"""

import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
CHANGELOG = PROJECT_DIR / "CHANGELOG.md"
ARCHIVE = PROJECT_DIR / "ARCHIVE.md"
RETENTION_DAYS = 7
DATED_HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2})$")


def split_sections(text: str) -> tuple[str, list[str]]:
    """Split the changelog into a preamble and a list of '## ' sections."""
    preamble, sections = [], []
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            sections.append(line)
        elif sections:
            sections[-1] += line
        else:
            preamble.append(line)
    return "".join(preamble), sections


def heading_of(section: str) -> str:
    """Return the first line of a section without its newline."""
    return section.splitlines()[0].rstrip()


def is_expired(section: str, cutoff: date) -> bool:
    """Return True if the section is a dated entry older than the cutoff."""
    match = DATED_HEADING.match(heading_of(section))
    if not match:
        return False
    return date.fromisoformat(match.group(1)) < cutoff


def archived_headings(archive_text: str) -> set[str]:
    """Return the '## ' headings already present in the archive."""
    _, sections = split_sections(archive_text)
    return {heading_of(section) for section in sections}


def archive_sections(sections: list[str], archive_text: str) -> str:
    """Return archive text with the given sections appended, skipping duplicates."""
    known = archived_headings(archive_text)
    fresh = [s for s in sections if heading_of(s) not in known]
    if not fresh:
        return archive_text
    if archive_text and not archive_text.endswith("\n"):
        archive_text += "\n"
    return archive_text + "\n" + "\n".join(s.rstrip("\n") + "\n" for s in fresh)


def main() -> int:
    """Archive expired dated entries and rewrite the changelog without them."""
    try:
        if not CHANGELOG.is_file():
            return 0
        text = CHANGELOG.read_text(encoding="utf-8")
        preamble, sections = split_sections(text)
        cutoff = date.today() - timedelta(days=RETENTION_DAYS)
        expired = [s for s in sections if is_expired(s, cutoff)]
        if not expired:
            return 0
        archive_text = ARCHIVE.read_text(encoding="utf-8") if ARCHIVE.is_file() else ""
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        ARCHIVE.write_text(archive_sections(expired, archive_text), encoding="utf-8")
        kept = [s for s in sections if not is_expired(s, cutoff)]
        CHANGELOG.write_text(preamble + "".join(kept), encoding="utf-8")
    except OSError as error:
        print(f"changelog archive failed: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
