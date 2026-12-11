"""Run awaitables at the same time without leaving any of them running after a failure."""

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


async def gather_all(*awaitables: Awaitable[T]) -> list[T]:
    """Return every result in order. When some fail, wait for all, then raise the first error.

    asyncio.gather alone would raise at the first failure and leave the others running with
    nobody to read their results. Cancelling the caller still cancels every awaitable.
    """
    results = await asyncio.gather(*awaitables, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results  # type: ignore[return-value]
