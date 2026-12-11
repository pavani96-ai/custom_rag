"""Test setup: guard rails stay off unless a test turns them on, so no test calls a model."""

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import pytest

os.environ.setdefault("GUARDRAILS_ENABLED", "false")
# Request limits count in Redis; no test uses it unless it turns the limit on itself.
os.environ.setdefault("RATE_LIMIT_QUESTIONS_PER_MINUTE", "0")
os.environ.setdefault("RATE_LIMIT_UPLOADS_PER_MINUTE", "0")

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


@pytest.fixture(autouse=True)
def default_embedding_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route tests use no database: every collection is on the default profile, not migrating."""
    from app.db import embedding_profile

    async def default_profile(db: Any, collection_id: Any) -> str:
        """Every collection uses the default embedding profile."""
        return "default"

    async def not_migrating(db: Any, collection_id: Any) -> bool:
        """No collection is changing its embedding model."""
        return False

    monkeypatch.setattr(embedding_profile, "collection_profile_id", default_profile)
    monkeypatch.setattr(embedding_profile, "is_migrating", not_migrating)
