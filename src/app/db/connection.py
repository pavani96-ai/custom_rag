"""Database connections for API requests."""

from collections.abc import AsyncIterator

from fastapi import Depends

from app.config.settings import Settings, get_settings
from app.db.database import AsyncDb, connect_async_db


async def get_db(settings: Settings = Depends(get_settings)) -> AsyncIterator[AsyncDb]:
    """Open an autocommit connection for one request and close it afterwards."""
    async with connect_async_db(settings.database_url) as db:
        yield db
