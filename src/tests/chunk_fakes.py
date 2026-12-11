"""A stand-in for the worker's ChunkStore: records writes and deletes, and calls no Neo4j."""

from typing import Any


class FakeChunkStore:
    """Holds the chunks an earlier run left, and records what the code under test does."""

    def __init__(
        self, existing: list[tuple[str, str]] | None = None, count: int = 0,
        delete_error: Exception | None = None, events: list | None = None,
    ) -> None:
        """Start with the earlier run's (chunk_id, text) pairs and the count to report."""
        self.existing = list(existing or [])
        self.counted = count
        self.delete_error = delete_error
        self.events = events if events is not None else []
        self.written: list[dict[str, Any]] = []
        self.deleted_documents: list[str] = []
        self.deleted_ids: list[list[str]] = []

    def count(self, document_id: str) -> int:
        """Return the configured count."""
        return self.counted

    def all_chunks(self, document_id: str, skip_references: bool = False) -> list[tuple[str, str]]:
        """Return the earlier run's chunks."""
        return list(self.existing)

    def write_chunks(self, rows: list[dict[str, Any]], prop: str = "embedding") -> int:
        """Record the rows."""
        self.written.extend(rows)
        return len(rows)

    def delete_document(self, document_id: str) -> int:
        """Record the deletion of every chunk of the document."""
        self.deleted_documents.append(document_id)
        return 0

    def delete_ids(self, chunk_ids: set[str]) -> int:
        """Record the deletion, or raise the configured error."""
        self.events.append(("delete", sorted(chunk_ids)))
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted_ids.append(sorted(chunk_ids))
        return len(chunk_ids)
