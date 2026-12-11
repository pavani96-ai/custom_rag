#!/usr/bin/env python3
"""Append one JSON line per file edit to the local audit trail.

Runs as a PostToolUse hook for Edit, Write, and MultiEdit. Claude Code sends the
tool call as JSON on stdin. Only paths are logged, never file contents or diffs.
Always exits 0 so auditing never blocks work.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

AUDIT_FILE = Path(
    os.environ.get("CLAUDE_PROJECT_DIR", "."), ".claude", "audit", "file-changes.jsonl"
)


def build_record(payload: dict) -> dict | None:
    """Return the audit record for a file-change tool call, or None to skip it."""
    if payload.get("tool_name") not in {"Edit", "Write", "MultiEdit"}:
        return None
    file_path = payload.get("tool_input", {}).get("file_path")
    if not file_path:
        return None
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": payload.get("session_id"),
        "tool": payload.get("tool_name"),
        "file_path": file_path,
    }


def append_record(record: dict, audit_file: Path = AUDIT_FILE) -> None:
    """Append one record as a JSON line, creating the folder if needed."""
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    with audit_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main() -> int:
    """Read the tool call from stdin and record it if it changed a file."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    record = build_record(payload)
    if record is not None:
        append_record(record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
