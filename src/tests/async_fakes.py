"""Helpers for async test fakes."""

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any


def aresult(call: Callable[..., Any]) -> Callable[..., Awaitable[Any]]:
    """Wrap a function so a test can patch it in where the code awaits the real one.

    The function may be plain or async; a result that is awaitable is awaited.
    """

    async def run(*args: Any, **kwargs: Any) -> Any:
        """Call the wrapped function and return its result (an exception propagates)."""
        result = call(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    return run


def fake_decision_client(client: Any) -> Callable[..., Any]:
    """Return a stand-in for open_decision_client that yields the given client (or None)."""

    @asynccontextmanager
    async def opened(_settings: Any) -> AsyncIterator[Any]:
        """Yield the fake client for the block."""
        yield client

    return opened


async def collect(items: AsyncIterator[Any]) -> list[Any]:
    """Return everything an async iterator yields, in order."""
    return [item async for item in items]
