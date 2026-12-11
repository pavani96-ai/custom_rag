#!/usr/bin/env python3
"""Block destructive shell commands before Claude Code runs them.

Claude Code sends the pending tool call as JSON on stdin. Exit code 2 blocks the
call and shows the message to Claude. Checks each sub-command (split on ;, &&, ||, |)
so that `cd x && rm -rf y` is caught too. Keep this file small; add patterns with a test.
"""

import json
import re
import sys

# Each pattern is checked against one sub-command at a time.
BLOCKED_PATTERNS = [
    # rm with a recursive flag, in any order: -r, -R, -rf, -fr, --recursive
    (r"\brm\b(?=.*\s-[a-zA-Z]*[rR])", "recursive rm"),
    (r"\brm\b.*--recursive", "recursive rm"),
    # rm of root, home, or the whole working tree
    (r"\brm\b.*\s(/|~|\*|\.)(\s|$)", "rm of root, home, or whole directory"),
    # find that deletes
    (r"\bfind\b.*-delete\b", "find -delete"),
    # removing folders, even empty ones
    (r"\b(rmdir|rd)\b", "rmdir"),
    # git commands that discard work
    (r"\bgit\s+reset\s+--hard\b", "git reset --hard"),
    (r"\bgit\s+clean\b.*-[a-zA-Z]*f", "git clean -f"),
    (r"\bgit\s+checkout\s+--\s", "git checkout -- (discards edits)"),
    (r"\bgit\s+branch\s+-D\b", "git branch -D"),
    (r"\bgit\s+push\b.*--force", "force push"),
    # disk and filesystem destruction
    (r"\bmkfs\b", "mkfs"),
    (r"\bdd\s+.*of=/dev/", "dd to a device"),
    (r"\bshred\b", "shred"),
]

# TEMPORARY (owner, 2026-12-09): plain rm/unlink/del of single files is allowed. Set to False to
# block every deletion command again. Recursive rm, rm of root/home/., find -delete, rmdir, and
# the git patterns above stay blocked either way.
ALLOW_SINGLE_FILE_DELETE = True
if not ALLOW_SINGLE_FILE_DELETE:
    BLOCKED_PATTERNS.append((r"\b(rm|unlink|del)\b", "delete command"))


def split_subcommands(command: str) -> list[str]:
    """Split a shell command line into sub-commands on common separators."""
    return [part.strip() for part in re.split(r"\|\||&&|;|\|", command) if part.strip()]


def find_violation(command: str) -> str | None:
    """Return the name of the first blocked pattern that matches, or None."""
    for part in split_subcommands(command):
        for pattern, label in BLOCKED_PATTERNS:
            if re.search(pattern, part):
                return label
    return None


def main() -> int:
    """Read the tool call from stdin and block it if it is destructive."""
    payload = json.load(sys.stdin)
    if payload.get("tool_name") != "Bash":
        return 0
    command = payload.get("tool_input", {}).get("command", "")
    label = find_violation(command)
    if label is None:
        return 0
    print(
        f"Blocked: destructive command ({label}). Ask the user to run it themselves "
        "if it is really needed.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
