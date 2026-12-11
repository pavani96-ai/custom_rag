#!/usr/bin/env python3
"""Save a state snapshot before Claude Code compacts the context window.

Runs as a PreCompact hook. Appends the time, current branch, short git status, and
the last part of CHANGELOG.md to .claude/audit/snapshots.md, so the project state is
recoverable after compaction. Never logs file contents beyond the changelog, and always
exits 0 so a failed snapshot never blocks compaction.
"""

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
SNAPSHOT_FILE = PROJECT_DIR / ".claude" / "audit" / "snapshots.md"
CHANGELOG_TAIL_LINES = 40
GIT_TIMEOUT_SECONDS = 10


def run_git(args: list[str]) -> str:
    """Run a git command in the project and return its output, or a note on failure."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "(git unavailable)"
    if result.returncode != 0:
        return f"(git error: {result.stderr.strip() or 'unknown'})"
    return result.stdout.strip() or "(clean)"


def changelog_tail() -> str:
    """Return the last lines of the changelog, or a note if it is missing."""
    changelog = PROJECT_DIR / "CHANGELOG.md"
    if not changelog.exists():
        return "(no CHANGELOG.md)"
    lines = changelog.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[-CHANGELOG_TAIL_LINES:])


def build_snapshot() -> str:
    """Build the markdown block for one snapshot."""
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return (
        f"\n## Snapshot {stamp}\n\n"
        f"Branch: {run_git(['rev-parse', '--abbrev-ref', 'HEAD'])}\n\n"
        f"Git status:\n```\n{run_git(['status', '--short'])}\n```\n\n"
        f"Changelog tail:\n```\n{changelog_tail()}\n```\n"
    )


def main() -> int:
    """Append a snapshot before compaction. Never block compaction."""
    try:
        SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with SNAPSHOT_FILE.open("a", encoding="utf-8") as handle:
            handle.write(build_snapshot())
    except OSError as error:
        print(f"snapshot failed: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
