"""A minimum gap between the starts of calls to one service (arXiv allows one every 3 s)."""

import asyncio
import time
from collections.abc import Callable

from agents.middleware.retry import Sleep


class Throttle:
    """Spaces calls at least min_interval seconds apart, across every task that shares it."""

    def __init__(
        self, min_interval_seconds: float, clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        """Keep the gap; tests pass a fake clock and sleep."""
        self._interval = min_interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next_start: float | None = None

    async def wait(self) -> None:
        """Return when the next call may start, and reserve the slot after it."""
        async with self._lock:
            now = self._clock()
            if self._next_start is not None and now < self._next_start:
                await self._sleep(self._next_start - now)
                now = self._next_start
            self._next_start = now + self._interval
