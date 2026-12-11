"""What the paper tools and the ingestion worker report: a registry row and an ingest result."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

# How one paper's ingestion ended: indexed, already indexed (same bytes), or why it did not.
IngestStatus = Literal["ingested", "duplicate", "failed", "timeout"]


class IngestOutcome(BaseModel):
    """The result of ingesting one paper. error is a safe message (RAG or arXiv text only)."""

    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    version: int
    status: IngestStatus
    document_id: UUID | None = None
    job_id: UUID | None = None
    error: str | None = None


PaperStatus = Literal[
    "queued", "ingesting", "ingested", "duplicate", "failed", "timeout", "superseded", "deleted"
]


class PaperRecord(BaseModel):
    """Where one version of one paper stands. error is a safe message (RAG or arXiv text only)."""

    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    version: int
    status: PaperStatus
    error: str | None = None
    document_id: UUID | None = None
