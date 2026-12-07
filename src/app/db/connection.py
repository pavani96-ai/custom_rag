"""Database connections for API requests."""

from collections.abc import Iterator

from fastapi import Depends

from app.config.settings import Settings, get_settings
from app.db.database import Db, connect_db


def get_db(settings: Settings = Depends(get_settings)) -> Iterator[Db]:
    """Open an autocommit connection for one request and close it afterwards."""
    with connect_db(settings.database_url) as db:
        yield db
