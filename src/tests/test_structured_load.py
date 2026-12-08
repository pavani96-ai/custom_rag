"""Tests for storing sheets: child tables for nested cells and per-collection grants.

PostgreSQL is a fake connection that records every statement and copied row.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from app.db.database import Db
from app.rag.structured import table_ingest
from app.rag.structured.table_ingest import ColumnSpec, Sheet, nested_children

COLLECTION = "12345678-1234-5678-1234-567812345678"
ROLE = '"rag_c_12345678123456781234567812345678"'


def statement_text(statement: Any) -> str:
    """Return a statement as text, whether it is a string or a psycopg sql object."""
    return statement if isinstance(statement, str) else statement.as_string(None)


class RecordingCursor:
    """Records statements and COPY rows on its connection."""

    def __init__(self, conn: "RecordingConnection") -> None:
        self.conn = conn
        self.description = [SimpleNamespace(name="found")]
        self.rowcount = 0

    def __enter__(self) -> "RecordingCursor":
        """Return self."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Nothing to clean up."""

    def execute(self, statement: Any, params: Any = None) -> None:
        """Record the statement."""
        self.conn.log.append(statement_text(statement))

    def fetchone(self) -> tuple | None:
        """Answer the role lookup."""
        return (1,) if self.conn.role_exists else None

    def fetchall(self) -> list[tuple]:
        """No earlier tables to drop."""
        return []

    @contextmanager
    def copy(self, statement: Any) -> Iterator["RecordingCursor"]:
        """Record the COPY and collect its rows."""
        self.conn.log.append(statement_text(statement))
        yield self

    def write_row(self, row: tuple) -> None:
        """Collect one copied row."""
        self.conn.copied.append(row)


class RecordingConnection:
    """A write connection that records statements, copied rows, and transactions."""

    def __init__(self, role_exists: bool) -> None:
        self.role_exists = role_exists
        self.log: list[str] = []
        self.copied: list[tuple] = []

    def cursor(self) -> RecordingCursor:
        """Return a recording cursor."""
        return RecordingCursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Run the block; nothing to commit."""
        yield


def orders_sheet() -> Sheet:
    """Two orders whose items cell holds a list of records, stored as literal text."""
    columns = [
        ColumnSpec("order_id", "Order ID", "text", 0, ("O1", "O2")),
        ColumnSpec("items", "items", "text", 0), ColumnSpec("total", "total", "numeric", 0),
    ]
    rows = [
        ("O1", "[{'sku': 'A1', 'qty': 2}, {'sku': 'B2', 'qty': 1}]", Decimal("30")),
        ("O2", "[{'sku': 'A1', 'qty': 5}]", Decimal("50")),
    ]
    return Sheet("data", columns, rows, [])


def write(role_exists: bool) -> RecordingConnection:
    """Write the orders sheet into a recording connection and return it."""
    conn = RecordingConnection(role_exists)
    table_ingest.write_sheets(
        Db(conn),
        collection_id=COLLECTION,
        document_id="doc-1",
        sheets=[orders_sheet()],  # type: ignore
    )
    return conn


def test_list_of_records_becomes_child_rows() -> None:
    """Each record in a list cell becomes one child row keyed to its sheet row."""
    child = nested_children("items", ["[{'sku': 'A1', 'qty': 2}]", None, "[{'sku': 'B'}]"])
    assert child is not None and child.shape == "dict_list"
    assert child.fields == ["sku", "qty"]
    assert child.rows == [
        {"source_row": 1, "sku": "A1", "qty": 2},
        {"source_row": 3, "sku": "B"},
    ]


def test_record_and_value_lists_become_child_rows() -> None:
    """A record cell becomes one child row; a list of values becomes a value column."""
    record = nested_children("customer", ["{'city': 'Bend', 'geo': {'zip': '97701'}}"])
    assert record is not None and record.shape == "dict"
    assert record.rows == [{"source_row": 1, "city": "Bend", "geo_zip": "97701"}]
    tags = nested_children("tags", ["['gift', 'sale']", "[]"])
    assert tags is not None and tags.fields == ["value"]
    assert [row["value"] for row in tags.rows] == ["gift", "sale"]


def test_plain_text_column_has_no_child() -> None:
    """Ordinary text, and text that only looks like a list, makes no child table."""
    assert nested_children("note", ["hello", "[not a list"]) is None


def test_child_fields_are_typed_like_columns() -> None:
    """Numeric child fields are stored as NUMERIC values, text fields keep their text."""
    child = nested_children("items", ["[{'sku': 'A1', 'qty': 2}]"])
    assert child is not None
    specs, rows = table_ingest.typed_child(child)
    assert [(spec.name, spec.kind) for spec in specs] == [("sku", "text"), ("qty", "numeric")]
    assert rows == [(1, "A1", Decimal("2"))]


def test_sheet_with_a_list_column_writes_a_child_table() -> None:
    """The main table and the items child table are created, filled, recorded, and granted."""
    conn = write(role_exists=True)
    dataset_id = table_ingest.dataset_id_for("doc-1", "data")
    main = table_ingest.table_name_for(dataset_id)
    child = table_ingest.child_table_for(dataset_id, "items")
    assert any(text.startswith(f'CREATE TABLE ds."{main}"') for text in conn.log)
    assert any(text.startswith(f'CREATE TABLE ds."{child}"') for text in conn.log)
    assert f'GRANT SELECT ON ds."{main}" TO {ROLE}' in conn.log
    assert f'GRANT SELECT ON ds."{child}" TO {ROLE}' in conn.log
    assert any("INSERT INTO dataset_child_tables" in text for text in conn.log)
    assert (1, "A1", Decimal("2")) in conn.copied
    assert (2, "A1", Decimal("5")) in conn.copied


def test_existing_collection_role_is_reused() -> None:
    """When the collection's role exists, no role is created."""
    conn = write(role_exists=True)
    assert not any(text.startswith("CREATE ROLE") for text in conn.log)


def test_missing_collection_role_is_created_for_rag_readonly() -> None:
    """A new collection gets a NOLOGIN role that rag_readonly can SET but not inherit."""
    conn = write(role_exists=False)
    assert f"CREATE ROLE {ROLE} NOLOGIN" in conn.log
    assert f"GRANT USAGE ON SCHEMA ds TO {ROLE}" in conn.log
    assert f'GRANT {ROLE} TO "rag_readonly" WITH INHERIT FALSE, SET TRUE' in conn.log


def test_table_names_are_built_from_uuids() -> None:
    """Stored names never contain user text and fit PostgreSQL's 63-character limit."""
    dataset_id = UUID("00000000-0000-0000-0000-000000000001")
    name = table_ingest.child_table_for(dataset_id, "a very long column name " * 5)
    assert name.startswith("d_") and len(name) == 34
