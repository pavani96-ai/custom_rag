"""Tests for the migration runner. A fake connection stands in for PostgreSQL."""

from pathlib import Path

from app.db.migrate import list_migrations, set_readonly_login

MIGRATIONS = Path(__file__).resolve().parents[1] / "app" / "db" / "migrations"


def test_migrations_are_ordered_and_named() -> None:
    """Migration files sort by number, so the core schema runs before the seed."""
    names = [path.name for path in list_migrations(MIGRATIONS)]
    assert names == [
        "0001_core_schema.sql", "0002_seed_dev_fixture.sql", "0003_document_pages.sql",
        "0004_conversation_summary.sql", "0005_conversation_memory.sql",
        "0006_unique_active_document_hash.sql", "0007_structured_datasets.sql",
        "0008_collection_roles.sql", "0009_drop_collection_role.sql", "0010_summary_trees.sql",
        "0011_drop_summary_trees.sql", "0012_document_summaries.sql", "0013_document_titles.sql",
        "0014_agents_registry.sql", "0015_agents_queue.sql", "0016_agents_checkpoints.sql",
        "0017_agents_papers_per_collection.sql", "0018_collection_research.sql",
        "0019_agents_papers_deleted.sql",
        "0020_research_backfill.sql",
        "0021_agents_papers_follow_collection.sql",
        "0022_embedding_migration.sql",
        "0023_embedding_migration_heartbeat.sql",
    ]


def test_collection_roles_replace_the_blanket_dataset_grant() -> None:
    """rag_readonly loses SELECT on ds and switches into one collection's role instead."""
    sql = (MIGRATIONS / "0008_collection_roles.sql").read_text(encoding="utf-8")
    assert "REVOKE SELECT ON ALL TABLES IN SCHEMA ds FROM rag_readonly" in sql
    assert "ALTER DEFAULT PRIVILEGES IN SCHEMA ds REVOKE SELECT ON TABLES FROM rag_readonly" in sql
    assert "TO rag_readonly WITH INHERIT FALSE, SET TRUE" in sql
    assert "CREATE TABLE dataset_child_tables (" in sql


class FakeDb:
    """Records the statements run, and answers the format() query with a fixed statement."""

    def __init__(self) -> None:
        """Start with no statements."""
        self.queries: list[tuple[str, tuple]] = []
        self.executed: list[str] = []

    def query_value(self, query: str, params: tuple = ()) -> str:
        """Record the query and return the ALTER ROLE statement PostgreSQL would build."""
        self.queries.append((query, params))
        return "ALTER ROLE rag_readonly LOGIN PASSWORD 'built'"

    def execute(self, query: str, params: tuple | None = None) -> int:
        """Record the statement."""
        self.executed.append(query)
        return 0


def test_readonly_login_uses_the_password_from_the_url_as_a_parameter() -> None:
    """The password reaches PostgreSQL's format(), never the SQL text, and the role is quoted."""
    db = FakeDb()
    url = "postgresql://rag_readonly:p%23ss$word@postgres:5432/rag"
    assert set_readonly_login(db, url) is True
    query, params = db.queries[0]
    assert params == ("rag_readonly", "p#ss$word")
    assert "p#ss" not in query
    assert db.executed == ["ALTER ROLE rag_readonly LOGIN PASSWORD 'built'"]


def test_readonly_login_is_skipped_without_that_role_and_password() -> None:
    """Another user, or no password, in the URL changes nothing."""
    db = FakeDb()
    assert set_readonly_login(db, "") is False
    assert set_readonly_login(db, "postgresql://rag:secret@postgres:5432/rag") is False
    assert set_readonly_login(db, "postgresql://rag_readonly@postgres:5432/rag") is False
    assert db.queries == [] and db.executed == []
