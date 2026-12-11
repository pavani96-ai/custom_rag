"""Request bodies of the gateway's HTTP routes."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    """Body of POST /query/stream: one research question over one collection."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    collection_id: UUID
    # The conversation this question continues (the `conversation_id` of an earlier `done`
    # event). Without one the gateway starts a conversation and returns its ID.
    conversation_id: UUID | None = None
