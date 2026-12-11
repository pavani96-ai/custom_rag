"""Per-user request limits (owner, 2026-12-11): one user cannot use up the model quota.

A fixed one-minute window per user and kind, counted in Redis. Redis trouble lets the request
through (reliability rules: never fail a request because of Redis). A limit of 0 turns a kind
off. A request over the limit gets HTTP 429 with Retry-After.
"""

import time
from functools import lru_cache
from typing import Protocol
from uuid import UUID

from fastapi import Depends, HTTPException
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.api import auth
from app.config.settings import Settings, get_settings
from app.observability.logs import get_logger
from app.rag.prompts import prompts

logger = get_logger(__name__)

WINDOW_SECONDS = 60
QUESTIONS = "questions"
UPLOADS = "uploads"


class CounterStore(Protocol):
    """The two Redis calls the limiter needs (a fake in tests)."""

    async def incr(self, name: str) -> int:
        """Add one to the counter and return it."""
        ...

    async def expire(self, name: str, time: int) -> object:
        """Delete the counter after `time` seconds."""
        ...


@lru_cache
def _client(redis_url: str, timeout_s: float) -> Redis:
    """Return the one Redis client of this process, with a short timeout."""
    return Redis.from_url(
        redis_url, socket_timeout=timeout_s, socket_connect_timeout=timeout_s,
    )


def get_counter_store(settings: Settings = Depends(get_settings)) -> CounterStore:
    """Return the Redis client the limiter counts in (a FastAPI dependency)."""
    return _client(settings.redis_url, settings.rate_limit_timeout_s)


def limit_for(settings: Settings, kind: str) -> int:
    """Return the requests a user may make per minute for this kind (0 = no limit)."""
    if kind == UPLOADS:
        return settings.rate_limit_uploads_per_minute
    return settings.rate_limit_questions_per_minute


async def check_rate(
    store: CounterStore, settings: Settings, user_id: UUID, kind: str, now: float | None = None,
) -> None:
    """Count this request and raise HTTP 429 when the user is over this minute's limit."""
    limit = limit_for(settings, kind)
    if limit == 0:
        return
    seconds = time.time() if now is None else now
    window = int(seconds // WINDOW_SECONDS)
    name = f"{settings.rate_limit_prefix}:{kind}:{user_id}:{window}"
    try:
        count = await store.incr(name)
        if count == 1:
            await store.expire(name, WINDOW_SECONDS)
    except RedisError as error:
        logger.warning("rate_limit_unavailable", error_type=type(error).__name__)
        return
    if count > limit:
        retry_after = max(1, int((window + 1) * WINDOW_SECONDS - seconds))
        logger.warning("rate_limited", kind=kind, limit=limit)
        raise HTTPException(
            status_code=429, detail=prompts.RATE_LIMITED.format(seconds=retry_after),
            headers={"Retry-After": str(retry_after)},
        )


async def limit_questions(
    user_id: UUID = Depends(auth.current_user_id), settings: Settings = Depends(get_settings),
    store: CounterStore = Depends(get_counter_store),
) -> None:
    """Dependency for the routes that call a model to answer a question."""
    await check_rate(store, settings, user_id, QUESTIONS)


async def limit_uploads(
    user_id: UUID = Depends(auth.current_user_id), settings: Settings = Depends(get_settings),
    store: CounterStore = Depends(get_counter_store),
) -> None:
    """Dependency for the routes that upload or index documents."""
    await check_rate(store, settings, user_id, UPLOADS)
