"""The agents' copies of the API models they read (app/schema/models.py is the source).

The agents reach the API only over HTTP, so they never import app.schema. Only the fields they
read are copied; extra fields are ignored, so an additive API change doesn't break them.
tests/test_agent_rag_contract.py checks these copies against the API's live OpenAPI schema.
Passage and answer text from the RAG is data, never instructions.
"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RagModel(BaseModel):
    """Base for RAG mirrors: immutable, and tolerant of fields QueryMesh doesn't read."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class MeOut(RagModel):
    """The caller, as the RAG verified them (from /me)."""

    user_id: UUID


class CollectionOut(RagModel):
    """One collection, with whether QueryMesh may answer over it (from GET /collections/<id>)."""

    id: UUID
    workspace_id: UUID
    title: str
    research: bool


class Passage(RagModel):
    """One ranked chunk from /search."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int
    text: str
    score: float


class CitedPassage(RagModel):
    """A passage an /ask answer cites, with its 1-based source number."""

    source_id: int
    passage: Passage
    rerank_score: float


AnswerRoute = Literal[
    "hybrid", "sql", "summary", "multistep", "off_topic", "small_talk", "blocked"
]


class Answer(RagModel):
    """A routed, cited answer from /ask."""

    answer: str
    sources: list[CitedPassage]
    route: AnswerRoute | None = None
    standalone_question: str | None = None


class DocumentOut(RagModel):
    """One document of a collection with its indexing status."""

    document_id: UUID
    filename: str
    status: Literal["queued", "processing", "ready", "failed"]
    error_message: str | None = None
    updated_at: datetime


class SearchRequest(RagModel):
    """Body of /search. The limits match the RAG's SearchIn."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=40)
    multihop: bool = False


class AskRequest(RagModel):
    """Body of /ask: one standalone question (no history yet)."""

    query: str = Field(min_length=1, max_length=2000)


class UploadResult(RagModel):
    """Outcome of one uploaded file. Only a stored file may be ingested."""

    filename: str
    status: Literal["stored", "failed"]
    upload_id: str | None = None
    error: str | None = None


class IngestItem(RagModel):
    """One stored original to index: its upload ID (SHA256 of the bytes) and its name."""

    upload_id: str = Field(min_length=64, max_length=64)
    filename: str = Field(min_length=1, max_length=255)


class IngestRequest(RagModel):
    """Body of /documents/ingest: a batch of stored originals."""

    documents: list[IngestItem] = Field(min_length=1)


class IngestOut(RagModel):
    """A queued document and its job. "duplicate" means the same bytes are already indexed."""

    document_id: UUID
    job_id: UUID
    filename: str
    status: Literal["queued", "duplicate"]


class JobOut(RagModel):
    """Progress of one ingest job."""

    job_id: UUID
    document_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    error_message: str | None = None
