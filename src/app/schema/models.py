

"""Pydantic models for HTTP requests and responses, and provider response payloads."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from typesafe_sdk import ChoiceAnswer, SystemOneResponse

ResponseFormat = Literal["auto", "prose", "bullets"]
ResponseLength = Literal["brief", "standard", "detailed"]
StepStatus = Literal["ok", "not_found", "failed", "blocked"]


class ResponsePreferences(BaseModel):
    """How answers are written in a collection. The defaults keep the model's own style."""

    format: ResponseFormat = "auto"
    length: ResponseLength = "standard"


class CollectionIn(BaseModel):
    """Setup fields for a new collection."""

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    instructions: str = Field(default="", max_length=8000)
    response_preferences: ResponsePreferences = Field(default_factory=ResponsePreferences)
    # QueryMesh may answer over this collection and add arXiv papers to it.
    research: bool = False


class MeOut(BaseModel):
    """The signed-in caller as the API resolved them (a verified token's user, or the dev user)."""

    user_id: UUID


class CollectionOut(BaseModel):
    """Stored collection returned to the caller."""

    id: UUID
    workspace_id: UUID
    title: str
    research: bool


class EmbeddingProfileIn(BaseModel):
    """Move a collection to this embedding profile (model:dimension, from the offered list)."""

    profile: str = Field(min_length=1, max_length=120)


class EmbeddingProfileOut(BaseModel):
    """The collection's embedding profile, the profiles on offer, and a rebuild's progress."""

    profile: str
    options: list[str]
    target: str | None = None
    status: str | None = None
    done: int = 0
    total: int = 0


class CollectionResearchIn(BaseModel):
    """Turn a collection's research flag on or off."""

    research: bool


class LinkUpload(BaseModel):
    """A web link to download and store as one document."""

    url: str = Field(min_length=8, max_length=2048)


class UploadResult(BaseModel):
    """Per-file outcome. Only stored files may be ingested."""

    filename: str
    status: Literal["stored", "failed"]
    upload_id: str | None = None
    error: str | None = None


class IngestItem(BaseModel):
    """One stored original to index: the upload ID from the upload response, and its name."""

    # A SHA-256 hex digest is always 64 characters.
    upload_id: str = Field(min_length=64, max_length=64)
    filename: str = Field(min_length=1, max_length=255)


class IngestIn(BaseModel):
    """A batch of finalized uploads to index. The batch size limit is checked in the route."""

    documents: list[IngestItem] = Field(min_length=1)


class IngestOut(BaseModel):
    """The queued document and the job that tracks its progress.

    "duplicate" means this collection already indexes the same bytes; the IDs are the existing ones.
    """

    document_id: UUID
    job_id: UUID
    filename: str
    status: Literal["queued", "duplicate"]


class SearchIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=40)
    # Set by the router for a question that needs several linked facts: a small model checks the
    # first search's passages and a missing fact is searched for on its own, and the graph branch
    # reads more chunks with its multihop weight. /search honors it too (the QueryMesh agents
    # send it). Plain callers leave it off.
    multihop: bool = False
    # Search only this ready document (the router sets it when the question names a document).
    document_id: UUID | None = None


class HistoryMessage(BaseModel):
    """One earlier message of a conversation, sent with an /ask follow-up."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AskIn(SearchIn):
    """One question for /ask, optionally a follow-up in a conversation.

    Send history (earlier messages, oldest first) or the conversation_id of a saved chat, not
    both. Either one lets a follow-up be rewritten into a question that stands on its own.
    /ask reads the conversation but never saves to it.
    """

    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    conversation_id: UUID | None = None

    @model_validator(mode="after")
    def one_history_source(self) -> "AskIn":
        """Reject a request that sends both history and a conversation ID."""
        if self.history and self.conversation_id is not None:
            raise ValueError("Send history or conversation_id, not both.")
        return self


class Passage(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int
    text: str
    # The document's title from ingest ("" for chunks indexed before titles). Not returned.
    document_title: str = Field("", exclude=True)
    score: float = Field(description="Relative fusion score (60% vector, 40% BM25).")
    # Set at ingest when the chunk holds instructions aimed at an AI assistant. Not returned.
    injection_risk: bool = Field(False, exclude=True)
    # The chunk's position in its document, used to find its neighbors. Not returned.
    chunk_index: int | None = Field(None, exclude=True)


class GeneratedAnswer(BaseModel):
    answer: str
    source_ids: list[int]


class CitedPassage(BaseModel):
    source_id: int
    passage: Passage
    rerank_score: float


class ExecutedQuery(BaseModel):
    """One table query a request ran: the SQL as the model wrote it and its result rows."""

    sql: str
    columns: list[str]
    rows: list[list[Any]]


class Answer(BaseModel):
    """An answer, its cited passages, and the route that answered it (None when not routed).

    route is the pipeline that produced the answer, so a table or summary that fell back to
    document search reports hybrid. standalone_question is the follow-up as it was rewritten
    and answered; it is set only when the rewrite changed the question. executed_sql lists the
    table queries that ran, only when the caller asks for them (evals).
    """

    answer: str
    sources: list[CitedPassage]
    retrieved_contexts: list[CitedPassage] | None = None
    route: Literal[
        "hybrid", "sql", "summary", "multistep", "off_topic", "small_talk", "blocked"
    ] | None = None
    standalone_question: str | None = None
    executed_sql: list[ExecutedQuery] | None = None


class EmbeddingItem(BaseModel):
    index: int
    embedding: list[float]


class RerankedResult(BaseModel):
    index: int
    relevance_score: FiniteFloat


class JobOut(BaseModel):
    """Progress of one ingest job. The document moves with the job."""

    job_id: UUID
    document_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    error_message: str | None = None


class DocumentOut(BaseModel):
    """One document of a collection with its indexing state, for the documents list."""

    document_id: UUID
    filename: str
    status: Literal["queued", "processing", "ready", "failed"]
    error_message: str | None = None
    updated_at: datetime


class ChatIn(BaseModel):
    """One question in a conversation. Omit conversation_id to start a new one."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None


class ConversationOut(BaseModel):
    """A saved conversation in the collection's history list."""

    id: UUID
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    """One saved message. Assistant messages carry the citations they used."""

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitedPassage]
    created_at: datetime


class ConversationDetail(BaseModel):
    """A conversation with its messages in order."""

    id: UUID
    title: str
    messages: list[MessageOut]


RouteKind = Literal["hybrid", "sql", "summary", "multistep", "off_topic", "blocked"]


class DatasetSummary(BaseModel):
    """One structured sheet in a collection, as the question router sees it."""

    table_name: str
    sheet_name: str
    filename: str
    columns: list[str]


class DocumentSummary(BaseModel):
    """One ready document in a collection, as the question router sees it."""

    document_id: str
    filename: str
    # The document's own title (TitleExtractor at ingest); "" before it is read.
    title: str = ""


class StepInput(BaseModel):
    """A value one plan step takes from an earlier step, under a variable name."""

    name: str = Field(description="Variable name, as used in {name} in the step question.")
    step: int = Field(description="ID of the earlier step whose answer fills this variable.")


class PlanStep(BaseModel):
    """One sub-question of a plan, its source, and the earlier steps it needs."""

    id: int = Field(description="Step number, starting at 1, in the order the steps run.")
    question: str = Field(description="The sub-question. Write {name} for each input value.")
    source: Literal["table", "documents"] = Field(
        description="table for a numbered table; documents for the uploaded documents."
    )
    table_number: int | None = Field(
        default=None, description="Number of the table a table step uses. None for documents."
    )
    join_tables: list[int] = Field(
        default_factory=list,
        description=(
            "Numbers of other tables this table step joins with table_number, only when one "
            "table does not hold every column the step needs. Empty for most steps."
        ),
    )
    output: str = Field(
        default="", description="Short name of the value this step produces, e.g. patient ID."
    )
    depends_on: list[int] = Field(
        default_factory=list, description="IDs of earlier steps that must finish first."
    )
    inputs: list[StepInput] = Field(
        default_factory=list, description="Values taken from earlier steps."
    )


class SummaryFocus(BaseModel):
    """Whether a summary question is about the document, and asks only for a general summary."""

    about_document: bool
    generic: bool


class Sufficiency(BaseModel):
    """The check of a multihop question's passages: enough, or the facts still missing."""

    sufficient: bool
    missing: list[str]


class QueryPlan(BaseModel):
    """The sub-questions that together answer one user question."""

    steps: list[PlanStep]


class RouteAnswers(SystemOneResponse):
    """The router's TypeSafe response: the route choice, and the table or document choice.

    Passed to system_one as response_model, so a missing or malformed route answer fails
    validation (and the router falls back to document search).
    """

    query_type: ChoiceAnswer
    dataset: ChoiceAnswer | None = None
    join_dataset: ChoiceAnswer | None = None
    document: ChoiceAnswer | None = None
    multihop: ChoiceAnswer | None = None
    whole_document: ChoiceAnswer | None = None
    injection: ChoiceAnswer | None = None


class AnswerRailAnswers(SystemOneResponse):
    """The answer rail's TypeSafe response: one yes/no choice, "yes" blocks the answer."""

    block: ChoiceAnswer


class RouteDecision(BaseModel):
    """The router's choice for one question. The router writes no query text.

    hybrid: keyword and vector search over the documents.
    sql: a question over one table; dataset_number is 1-based in the router's list.
    summary: summarizes one document; document_number is 1-based in the router's list.
    multistep: several parts, or one part needs another's answer, from tables, documents, or
    both. Answered by plan-and-execute.
    off_topic: about nothing in the collection; refused with no search (2026-12-08).
    blocked: the router's injection choice said yes; refused with no search (2026-12-08).
    """

    route: RouteKind
    dataset_number: int | None = None
    # sql only: a second table the one query joins with the first (1-based, like dataset_number).
    join_dataset_number: int | None = None
    document_number: int | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=300)
    # True when the answer needs facts linked across the text. Document search then reads more
    # graph chunks (not a route: the question still uses hybrid search).
    multihop: bool = False
