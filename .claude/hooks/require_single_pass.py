"""PreToolUse hook: block a v4 eval run that would use more than one pass.

Enforces the saved rule: run v4 evals with V4_PASSES=1 to limit token cost.
Reads the hook payload from stdin and emits a deny decision as JSON.
"""

import json
import re
import sys

RUN_PATTERN = re.compile(r"make\s+(?:\S+\s+)*eval-v4-run")
SINGLE_PASS = re.compile(r"V4_PASSES=1(?!\d)")


def needs_single_pass(command: str) -> bool:
    """Return True when the command runs the v4 eval without V4_PASSES=1."""
    return bool(RUN_PATTERN.search(command)) and not SINGLE_PASS.search(command)


def deny(reason: str) -> None:
    """Print a PreToolUse deny decision."""
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )


def main() -> None:
    """Deny `make eval-v4-run` unless V4_PASSES=1 is set."""
    payload = json.load(sys.stdin)
    command = str(payload.get("tool_input", {}).get("command", ""))
    if needs_single_pass(command):
        deny("Run the v4 eval with V4_PASSES=1 (token cost; owner's rule).")


if __name__ == "__main__":
    main()
