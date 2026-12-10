"""gather_all: results in order, every awaitable finishes, the first error is raised."""

import asyncio

import pytest

from app.utils.concurrency import gather_all


@pytest.mark.anyio
async def test_results_come_back_in_order() -> None:
    """Slower awaitables do not change the order of the results."""

    async def value(number: int, delay: float) -> int:
        """Return the number after a delay."""
        await asyncio.sleep(delay)
        return number

    assert await gather_all(value(1, 0.02), value(2, 0.0)) == [1, 2]


@pytest.mark.anyio
async def test_a_failure_waits_for_the_others_then_raises() -> None:
    """The failing awaitable's error is raised, but only after the other one has finished."""
    finished: list[str] = []

    async def fail() -> None:
        """Raise at once."""
        raise ValueError("boom")

    async def slow() -> None:
        """Finish after the failure."""
        await asyncio.sleep(0.02)
        finished.append("slow")

    with pytest.raises(ValueError, match="boom"):
        await gather_all(fail(), slow())
    assert finished == ["slow"]
