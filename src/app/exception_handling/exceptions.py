"""Domain exceptions raised by storage, providers, search, ingest, tables, and planning."""


class StorageError(Exception):
    """Raised when an original cannot be written to or read from storage."""


class OriginalNotStoredError(Exception):
    """The original for an upload ID is not in storage, so it cannot be indexed."""


class EmbeddingError(Exception):
    """The embedding service could not return usable vectors."""


class RerankError(Exception):
    """Vertex AI did not return a usable reranking result."""


class PlanError(ValueError):
    """The plan cannot be used. The message says why."""


class DatasetLimitError(ValueError):
    """Raised when an upload exceeds the row or column limit. The document then fails."""


class UnsafeQueryError(ValueError):
    """The model's SQL is not allowed. The message is sent back to the model for a retry."""


class StaleIndexError(Exception):
    """A stored chunk lacks fields the current layout needs: its document was indexed earlier."""
