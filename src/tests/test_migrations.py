"""Tests for the migration runner. A fake connection stands in for PostgreSQL."""

from pathlib import Path

from app.db.migrate import list_migrations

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
    ]


def test_summary_tree_tables_are_dropped_nodes_first() -> None:
    """Summaries no longer store a tree: 0011 drops both tables, the referencing one first."""
    sql = (MIGRATIONS / "0011_drop_summary_trees.sql").read_text(encoding="utf-8")
    assert "DROP TABLE IF EXISTS summary_tree_nodes;" in sql
    assert "DROP TABLE IF EXISTS summary_trees;" in sql
    assert sql.index("summary_tree_nodes;") < sql.index("summary_trees;")


def test_collection_roles_replace_the_blanket_dataset_grant() -> None:
    """rag_readonly loses SELECT on ds and switches into one collection's role instead."""
    sql = (MIGRATIONS / "0008_collection_roles.sql").read_text(encoding="utf-8")
    assert "REVOKE SELECT ON ALL TABLES IN SCHEMA ds FROM rag_readonly" in sql
    assert "ALTER DEFAULT PRIVILEGES IN SCHEMA ds REVOKE SELECT ON TABLES FROM rag_readonly" in sql
    assert "TO rag_readonly WITH INHERIT FALSE, SET TRUE" in sql
    assert "CREATE TABLE dataset_child_tables (" in sql


def test_deleting_a_collection_drops_its_tables_and_role() -> None:
    """Before a collection row goes, its ds tables and rag_c_ role are dropped, grants first."""
    sql = (MIGRATIONS / "0009_drop_collection_role.sql").read_text(encoding="utf-8")
    assert "BEFORE DELETE ON collections" in sql
    assert "'rag_c_' || replace(OLD.id::text, '-', '')" in sql
    assert "DROP TABLE IF EXISTS ds.%I" in sql
    assert sql.index("DROP OWNED BY %I") < sql.index("DROP ROLE %I")


def test_role_name_matches_between_python_and_sql() -> None:
    """The trigger builds the same role name as dataset_access.collection_role."""
    from uuid import UUID

    from app.db.dataset_access import collection_role

    collection_id = UUID("265df8aa-c661-4f7b-80fd-48fe09318a4c")
    assert collection_role(collection_id) == "rag_c_" + str(collection_id).replace("-", "")


def test_core_schema_declares_job_and_outbox_tables() -> None:
    """The core migration creates the job, outbox, and index pointer tables."""
    sql = (MIGRATIONS / "0001_core_schema.sql").read_text(encoding="utf-8")
    for table in ["jobs", "outbox", "index_pointers", "artifacts", "messages"]:
        assert f"CREATE TABLE {table} (" in sql
