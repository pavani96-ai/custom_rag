"""Apply SQL migrations in filename order. Each file runs once, inside its own transaction."""

import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from app.config.settings import get_settings
from app.db.database import Db, connect_db
from app.db.dataset_access import READONLY_ROLE

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

CREATE_TRACKING_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def list_migrations(directory: Path) -> list[Path]:
    """Return the migration files in the directory, sorted by name."""
    return sorted(directory.glob("*.sql"))


def apply_migrations(db: Db, directory: Path) -> list[str]:
    """Apply every migration not yet recorded and return the versions applied."""
    db.execute(CREATE_TRACKING_TABLE)
    done = {row["version"] for row in db.query("SELECT version FROM schema_migrations")}
    applied: list[str] = []
    for path in list_migrations(directory):
        if path.name not in done:
            _apply_one(db, path)
            applied.append(path.name)
    return applied


def _apply_one(db: Db, path: Path) -> None:
    """Run one migration file and record it, in one transaction."""
    with db.transaction():
        db.execute(path.read_text(encoding="utf-8"))
        db.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,))


def set_readonly_login(db: Db, readonly_url: str) -> bool:
    """Give rag_readonly its login, with the password from READONLY_DATABASE_URL.

    Migration 0007 creates the role NOLOGIN because a migration cannot hold a password. This runs
    after the migrations on every `make migrate` (setting the same password again changes
    nothing), so no manual ALTER ROLE step is left. Returns False when the URL names another user
    or has no password, and then changes nothing.
    """
    parts = urlsplit(readonly_url)
    if parts.username != READONLY_ROLE or not parts.password:
        return False
    statement = db.query_value(
        "SELECT format('ALTER ROLE %%I LOGIN PASSWORD %%L', %s::text, %s::text)",
        (READONLY_ROLE, unquote(parts.password)),
    )
    db.execute(statement)
    return True


def main() -> int:
    """Connect using DATABASE_URL and apply pending migrations."""
    settings = get_settings()
    if not settings.database_url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        return 1
    with connect_db(settings.database_url) as db:
        for version in apply_migrations(db, MIGRATIONS_DIR):
            print(f"applied {version}")
        if set_readonly_login(db, settings.readonly_database_url):
            print(f"login set for {READONLY_ROLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
