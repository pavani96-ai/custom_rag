"""Tests for the migration runner. A fake connection stands in for PostgreSQL."""

from pathlib import Path

from app.db.migrate import list_migrations

MIGRATIONS = Path(__file__).resolve().parents[1] / "app" / "db" / "migrations"


def test_migrations_are_ordered_and_named() -> None:
    """Migration files sort by number, so the core schema runs before the seed."""
    names = [path.name for path in list_migrations(MIGRATIONS)]
    assert names == [
        "0001_core_schema.sql",
        "0002_seed_dev_fixture.sql",
        "0003_document_pages.sql",
        "0004_conversation_summary.sql",
        "0005_conversation_memory.sql",
        "0006_unique_active_document_hash.sql",
        "0007_structured_datasets.sql",
        "0008_collection_roles.sql",
    ]


def test_collection_roles_replace_the_blanket_dataset_grant() -> None:
    """rag_readonly loses SELECT on ds and switches into one collection's role instead."""
    sql = (MIGRATIONS / "0008_collection_roles.sql").read_text(encoding="utf-8")
    assert "REVOKE SELECT ON ALL TABLES IN SCHEMA ds FROM rag_readonly" in sql
    assert "ALTER DEFAULT PRIVILEGES IN SCHEMA ds REVOKE SELECT ON TABLES FROM rag_readonly" in sql
    assert "TO rag_readonly WITH INHERIT FALSE, SET TRUE" in sql
    assert "CREATE TABLE dataset_child_tables (" in sql


def test_core_schema_declares_job_and_outbox_tables() -> None:
    """The core migration creates the job, outbox, and index pointer tables."""
    sql = (MIGRATIONS / "0001_core_schema.sql").read_text(encoding="utf-8")
    for table in ["jobs", "outbox", "index_pointers", "artifacts", "messages"]:
        assert f"CREATE TABLE {table} (" in sql
