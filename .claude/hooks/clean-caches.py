#!/usr/bin/env python3
"""Remove regenerable tool caches from the project when a session ends.

Runs as a SessionEnd hook. Deletes only cache folders inside the project that tools
rebuild on their own: __pycache__, .pytest_cache, .mypy_cache, and .ruff_cache.
It never touches .venv, .claude/audit (the audit trail), source files, or anything
outside the project folder. Always exits 0 so cleanup never blocks the session.
"""

import os
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
CACHE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_DIRS = {".venv", ".git", "audit"}


def find_cache_dirs(root: Path) -> list[Path]:
    """Return cache folders under root, without descending into skipped folders."""
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in list(dirnames):
            if name in CACHE_NAMES:
                found.append(current / name)
                dirnames.remove(name)
    return found


def is_inside_project(path: Path) -> bool:
    """Return True only if path resolves to a location inside the project folder."""
    resolved = path.resolve()
    return resolved != PROJECT_DIR and PROJECT_DIR in resolved.parents


def main() -> int:
    """Remove project cache folders and report how many were removed."""
    removed = 0
    for cache in find_cache_dirs(PROJECT_DIR):
        if not is_inside_project(cache):
            continue
        try:
            shutil.rmtree(cache)
            removed += 1
        except OSError as error:
            print(f"cache cleanup skipped {cache}: {error}", file=sys.stderr)
    print(f"removed {removed} cache folder(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
