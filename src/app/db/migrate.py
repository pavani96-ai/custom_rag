"""Apply SQL migrations in filename order. Each file runs once, inside its own transaction."""

import sys
from pathlib import Path

from app.config.settings import get_settings
from app.db.database import Db, connect_db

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


def main() -> int:
    """Connect using DATABASE_URL and apply pending migrations."""
    url = get_settings().database_url
    if not url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        return 1
    with connect_db(url) as db:
        for version in apply_migrations(db, MIGRATIONS_DIR):
            print(f"applied {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
