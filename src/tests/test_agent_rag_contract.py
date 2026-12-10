"""Contract test: the agents' RAG client models must match this repo's API schema.

The agents reach the API only over HTTP, so they keep their own copies of the models they read
(src/agents/retrieval/models.py). This test checks those copies against the API's live OpenAPI
schema, so a route or model change that would break the agents fails here first.
"""

from typing import Any

from pydantic import BaseModel

from agents.retrieval.models import (
    Answer,
    AskRequest,
    CitedPassage,
    DocumentOut,
    IngestItem,
    IngestOut,
    IngestRequest,
    JobOut,
    Passage,
    SearchRequest,
    UploadResult,
)
from app.api.main import app

IGNORED_KEYS = {"title", "description", "default"}

RESPONSES = [(Passage, "Passage"), (CitedPassage, "CitedPassage"), (Answer, "Answer"),
             (DocumentOut, "DocumentOut"), (UploadResult, "UploadResult"),
             (IngestOut, "IngestOut"), (JobOut, "JobOut")]  # fmt: skip


OPENAPI: dict[str, Any] = app.openapi()
RAG_SCHEMAS: dict[str, Any] = OPENAPI["components"]["schemas"]

REQUESTS = [(SearchRequest, "SearchIn"), (AskRequest, "AskIn"), (IngestRequest, "IngestIn"),
            (IngestItem, "IngestItem")]  # fmt: skip


def shape(schema: object) -> object:
    """Normalize a JSON schema fragment: drop docs and defaults, refs by name, numbers as float."""
    if isinstance(schema, dict):
        return {k: shape(v) for k, v in schema.items() if k not in IGNORED_KEYS}
    if isinstance(schema, list):
        return [shape(item) for item in schema]
    if isinstance(schema, str) and schema.startswith("#/"):
        return schema.rsplit("/", 1)[-1]
    if isinstance(schema, int | float) and not isinstance(schema, bool):
        return float(schema)
    return schema


def our_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return the mirrored model's JSON schema as the RAG would publish it."""
    return model.model_json_schema(mode="serialization")


EVERY_MIRRORED_FIELD_MATCHES_THE_RAG_CASES = RESPONSES + REQUESTS


def test_every_mirrored_field_matches_the_rag() -> None:
    """Each field we mirror exists in the RAG with the same type, format, enum, and limits."""
    for model, rag_name in EVERY_MIRRORED_FIELD_MATCHES_THE_RAG_CASES:
        rag_properties = RAG_SCHEMAS[rag_name]["properties"]
        for field, schema in our_schema(model)["properties"].items():
            assert field in rag_properties, f"{rag_name}.{field} is gone from the RAG"
            assert shape(schema) == shape(rag_properties[field]), f"{rag_name}.{field} changed"


REQUESTS_SEND_EVERY_REQUIRED_FIELD_CASES = REQUESTS


def test_requests_send_every_required_field() -> None:
    """Every field the RAG requires in a request body is one we send."""
    for model, rag_name in REQUESTS_SEND_EVERY_REQUIRED_FIELD_CASES:
        required = set(RAG_SCHEMAS[rag_name].get("required", []))
        missing = required - set(our_schema(model)["properties"])
        assert not missing, f"{rag_name} now requires {missing}"
