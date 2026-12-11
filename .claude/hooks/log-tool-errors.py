#!/usr/bin/env python3
"""Append one JSON line per failed tool call to the local error log.

Runs as a PostToolUseFailure hook. Claude Code sends the failed tool call as JSON
on stdin. The error text is cut to 200 characters, and a few common secret patterns
are masked before writing. Always exits 0 so logging never blocks work.
"""

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ERROR_FILE = Path(
    os.environ.get("CLAUDE_PROJECT_DIR", "."), ".claude", "audit", "tool-errors.jsonl"
)
MAX_ERROR_CHARS = 200
# Mask things that look like tokens or keys before they reach the log.
SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{12,}|(?i:bearer)\s+\S+|"
    r"(?i:api[_-]?key|token|password|secret)\s*[=:]\s*\S+)"
)


def clean_error(raw: object) -> str:
    """Return the error text as a short string with secret-like values masked."""
    text = raw if isinstance(raw, str) else json.dumps(raw, default=str)
    masked = SECRET_PATTERN.sub("[REDACTED]", text)
    return masked[:MAX_ERROR_CHARS]


def build_record(payload: dict) -> dict:
    """Return the error record for a failed tool call."""
    tool_input = payload.get("tool_input", {}) or {}
    target = tool_input.get("file_path") or tool_input.get("command") or ""
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": payload.get("session_id"),
        "tool": payload.get("tool_name"),
        "target": str(target)[:200],
        "error": clean_error(payload.get("error", "")),
    }


def append_record(record: dict, error_file: Path = ERROR_FILE) -> None:
    """Append one record as a JSON line, creating the folder if needed."""
    error_file.parent.mkdir(parents=True, exist_ok=True)
    with error_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main() -> int:
    """Read the failed tool call from stdin and log it."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    append_record(build_record(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
