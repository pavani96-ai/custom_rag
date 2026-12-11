"""The per-user request limit counts in a fake store and fails open. No Redis is used."""

from uuid import uuid4

import pytest
from fastapi import HTTPException
from redis.exceptions import RedisError

from app.api import rate_limit
from app.config.settings import get_settings

pytestmark = pytest.mark.anyio


class FakeCounter:
    """An in-memory counter with the two calls the limiter makes."""

    def __init__(self, fail: bool = False) -> None:
        """Start empty; `fail` makes every call raise like a Redis outage."""
        self.counts: dict[str, int] = {}
        self.expiries: dict[str, int] = {}
        self.fail = fail

    async def incr(self, name: str) -> int:
        """Add one to the named counter."""
        if self.fail:
            raise RedisError("down")
        self.counts[name] = self.counts.get(name, 0) + 1
        return self.counts[name]

    async def expire(self, name: str, time: int) -> None:
        """Record the expiry."""
        self.expiries[name] = time


def settings_with(**update: int):  # type: ignore[no-untyped-def]
    """Return the settings with the given limits."""
    return get_settings().model_copy(update=update)


async def test_a_user_over_the_limit_gets_429_with_retry_after() -> None:
    """The third request in a minute is refused when the limit is 2; the others pass."""
    store, user = FakeCounter(), uuid4()
    settings = settings_with(rate_limit_questions_per_minute=2)
    await rate_limit.check_rate(store, settings, user, rate_limit.QUESTIONS, now=1000.0)
    await rate_limit.check_rate(store, settings, user, rate_limit.QUESTIONS, now=1001.0)
    with pytest.raises(HTTPException) as caught:
        await rate_limit.check_rate(store, settings, user, rate_limit.QUESTIONS, now=1002.0)
    assert caught.value.status_code == 429
    assert caught.value.headers == {"Retry-After": "18"}
    assert list(store.expiries.values()) == [60]


async def test_the_limit_is_per_user_per_kind_and_resets_next_minute() -> None:
    """Another user, another kind, and the next window each start from zero."""
    store, user = FakeCounter(), uuid4()
    settings = settings_with(
        rate_limit_questions_per_minute=1, rate_limit_uploads_per_minute=1
    )
    await rate_limit.check_rate(store, settings, user, rate_limit.QUESTIONS, now=1000.0)
    await rate_limit.check_rate(store, settings, uuid4(), rate_limit.QUESTIONS, now=1000.0)
    await rate_limit.check_rate(store, settings, user, rate_limit.UPLOADS, now=1000.0)
    await rate_limit.check_rate(store, settings, user, rate_limit.QUESTIONS, now=1065.0)


async def test_zero_turns_the_limit_off_and_a_redis_outage_lets_requests_through() -> None:
    """A limit of 0 counts nothing; Redis errors never fail a request."""
    store, user = FakeCounter(), uuid4()
    for _ in range(3):
        await rate_limit.check_rate(
            store, settings_with(rate_limit_questions_per_minute=0), user, rate_limit.QUESTIONS
        )
    assert store.counts == {}
    down = FakeCounter(fail=True)
    settings = settings_with(rate_limit_questions_per_minute=1)
    for _ in range(3):
        await rate_limit.check_rate(down, settings, user, rate_limit.QUESTIONS)
