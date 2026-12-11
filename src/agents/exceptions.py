"""Every exception the QueryMesh agents raise or handle, in one place."""


class ModelOutputError(Exception):
    """The model's reply did not match its schema, or ended before it was complete."""

    def __init__(self, stage: str) -> None:
        """Name the stage whose reply was unusable (never the reply: it holds user text)."""
        super().__init__(f"{stage}: the model reply did not match its schema")
        self.stage = stage


class CitationError(Exception):
    """The drafted answer cites a number that is not a passage it was given, or cites nothing."""


class BudgetExceededError(Exception):
    """A question used up one of its caps; the graph stops and answers with what it has."""

    def __init__(self, cap: str, used: float, limit: float) -> None:
        """Record which cap was hit and by how much."""
        super().__init__(f"{cap} cap reached ({used} of {limit})")
        self.cap = cap
        self.used = used
        self.limit = limit


class RagError(Exception):
    """The RAG refused a request or could not be reached. The message is safe to show."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Keep the message and the HTTP status, when there was a response."""
        super().__init__(message)
        self.status_code = status_code


class ArxivError(Exception):
    """The arXiv API refused a request, failed, or sent something unusable."""


class WorkerError(Exception):
    """A worker could not be reached, timed out, or failed in a way that has no better type.

    The message is safe to show: it names the worker and the problem, never user text.
    """


class WorkerUnreachableError(WorkerError):
    """No connection to a worker could be made, so the request never arrived and may be repeated.

    A call that reached the worker and then timed out is a plain `WorkerError`: the worker may
    have spent money on it, so it is not repeated.
    """
