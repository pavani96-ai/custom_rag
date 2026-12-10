"""Test setup: guard rails stay off unless a test turns them on, so no test calls a model."""

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import pytest

os.environ.setdefault("GUARDRAILS_ENABLED", "false")

# Fixtures for the agent tests (src/agents): settings, a span collector, RAG payloads.
pytest_plugins = ["agent_fixtures"]

SearchClientFactory = Callable[..., AbstractContextManager[Any]]


@pytest.fixture
def fake_search_client() -> Callable[[Any], SearchClientFactory]:
    """Return a builder of search_client stand-ins that open the given fake client."""

    def build(client: Any) -> SearchClientFactory:
        """Make a search_client replacement that yields client."""

        @contextmanager
        def opened(*_args: Any, **_kwargs: Any) -> Iterator[Any]:
            """Yield the fake client; nothing to close."""
            yield client

        return opened

    return build
