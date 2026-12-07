"""Test setup: guard rails stay off unless a test turns them on, so no test calls a model."""

import os

os.environ.setdefault("GUARDRAILS_ENABLED", "false")
