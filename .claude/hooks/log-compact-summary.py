#!/usr/bin/env python3
"""Log the generated summary after a context compaction.

Runs as a SessionStart hook with matcher "compact". Reads the transcript named in the
hook payload and appends every message marked isCompactSummary to
.claude/audit/summaries.md. Always exits 0 so logging never blocks the session.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
SUMMARY_FILE = PROJECT_DIR / ".claude" / "audit" / "summaries.md"


def extract_summaries(transcript: Path) -> list[str]:
    """Return the text of each compact-summary message in the transcript."""
    summaries = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("isCompactSummary") is not True:
            continue
        summaries.append(message_text(record))
    return summaries


def message_text(record: dict) -> str:
    """Return the plain text of a transcript record, whatever its content shape."""
    content = record.get("message", {}).get("content", "")
    if isinstance(content, str):
        return content
    parts = [item.get("text", "") for item in content if isinstance(item, dict)]
    return "\n".join(part for part in parts if part)


def main() -> int:
    """Append any compaction summaries from the current transcript to the log."""
    try:
        payload = json.load(sys.stdin)
        transcript = Path(payload.get("transcript_path", ""))
        if not transcript.is_file():
            return 0
        summaries = extract_summaries(transcript)
        if not summaries:
            return 0
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with SUMMARY_FILE.open("a", encoding="utf-8") as handle:
            for summary in summaries:
                handle.write(f"\n## Compaction summary {stamp}\n\n{summary}\n")
    except (OSError, json.JSONDecodeError) as error:
        print(f"summary log failed: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
