"""Tests that the rails are built once even when two requests ask at the same moment."""

import threading
import time
from typing import Any

import pytest

from app.guardrails import rails


def test_concurrent_first_requests_build_the_rails_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two threads asking for the same config build it once, not twice."""
    builds: list[str] = []

    def slow_build(name: str) -> Any:
        builds.append(name)
        time.sleep(0.05)
        return object()

    rails._build_rails.cache_clear()
    monkeypatch.setattr(rails, "register_guard_provider", lambda: None)
    monkeypatch.setattr(rails.RailsConfig, "from_path", lambda path: path)
    monkeypatch.setattr(rails, "LLMRails", slow_build)
    threads = [threading.Thread(target=rails._rails, args=("conversation",)) for _ in range(4)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    rails._build_rails.cache_clear()
    assert len(builds) == 1
