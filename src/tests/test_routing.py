"""Tests for the decision-model router: route labels, table and document numbers, failures.

The TypeSafe client is a fake. No provider calls are made.
"""

from typing import Any

import pytest
from typesafe_sdk import Choice, ChoiceAnswer, Usage

from app.config.settings import get_settings
from app.rag.providers import typesafe
from app.rag.routing import classifier
from app.rag.routing.classifier import (
    RouterAnswerInvalid,
    RouterUnavailable,
    classify_question,
    table_for,
)
from app.schema.models import (
    DatasetSummary,
    DocumentSummary,
    RouteAnswers,
)

pytestmark = pytest.mark.anyio

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    ),
    DatasetSummary(
        table_name="d_bbb", sheet_name="Patients", filename="records.json", columns=["id", "age"]
    ),
]


def _choice(label: str, confidence: float = 0.9) -> ChoiceAnswer:
    """Build a typed choice answer."""
    return ChoiceAnswer(choice=label, confidence=confidence, probabilities={label: confidence})


class FakeClient:
    """Stands in for the TypeSafe client. Returns the configured answers as RouteAnswers."""

    def __init__(
        self, query_type: str = "hybrid", dataset: str | None = None,
        error: Exception | None = None, document: str | None = None,
        confidence: float = 0.9, join_dataset: str | None = None, multihop: str | None = None,
        whole_document: str | None = None,
    ) -> None:
        self.query_type = query_type
        self.dataset = dataset
        self.document = document
        self.join_dataset = join_dataset
        self.multihop = multihop
        self.whole_document = whole_document
        self.confidence = confidence
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def system_one(
        self, state: str, questions: dict[str, Choice], model: str | None = None,
        response_model: type | None = None,
    ) -> RouteAnswers:
        """Record the request and return the typed answers."""
        call = {"state": state, "questions": questions, "model": model}
        self.calls.append({**call, "response_model": response_model})
        if self.error is not None:
            raise self.error
        return RouteAnswers(
            model=model or "m", usage=Usage(input_tokens=10, output_tokens=1),
            query_type=_choice(self.query_type, self.confidence),
            dataset=_choice(self.dataset, 0.8) if self.dataset is not None else None,
            document=_choice(self.document, 0.8) if self.document is not None else None,
            join_dataset=_optional(self.join_dataset), multihop=_optional(self.multihop),
            whole_document=_optional(self.whole_document),
        )


def _optional(label: str | None) -> ChoiceAnswer | None:
    """Build a typed choice answer, or None when the question was not answered."""
    return _choice(label, 0.8) if label is not None else None


def criteria(client: FakeClient, name: str = "query_type") -> dict:
    """Return the criteria of one question the client was sent."""
    return dict(client.calls[0]["questions"][name].criteria)


def capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    """Record every warning event and its fields."""
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        classifier.logger, "warning", lambda event, **details: events.append((event, details))
    )
    return events


async def test_no_tables_skips_the_model() -> None:
    """Without tables the model is not called, and the question is answered by hybrid search."""
    client = FakeClient(query_type="sql", dataset="1")
    decision = await classify_question(client, "jev-latest", "How many?", [])
    assert decision.route == "hybrid"
    assert client.calls == []


async def test_sql_route_takes_the_chosen_table() -> None:
    """A sql choice with a valid table number returns that table."""
    decision = await classify_question(
        FakeClient(query_type="sql", dataset="2"), "m", "Ages?", DATASETS
    )
    assert decision.route == "sql"
    assert decision.dataset_number == 2
    assert table_for(decision, DATASETS) == "d_bbb"


async def test_unknown_query_type_raises_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A label outside the offered routes is an invalid answer, and the log names the label."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        await classify_question(FakeClient(query_type="multiquery"), "m", "Q?", DATASETS)
    assert events == [("router_route_unknown", {"choice": "multiquery"})]


async def test_model_error_raises_router_unavailable() -> None:
    """A call that still fails after the SDK's retries raises; it is never hybrid search."""
    with pytest.raises(RouterUnavailable):
        await classify_question(FakeClient(error=RuntimeError("down")), "m", "Q?", DATASETS)


def test_decision_client_retries_a_busy_router_from_settings() -> None:
    """The client's retry policy takes its retries and backoff from settings."""
    settings = get_settings().model_copy(
        update={
            "router_max_retries": 4, "router_backoff_initial_s": 1.0,
            "router_backoff_max_s": 8.0,
        }
    )
    retry = typesafe._retry_policy(settings)
    assert (retry.max_retries, retry.backoff_initial, retry.backoff_max) == (4, 1.0, 8.0)
    assert {429, 503}.issubset(retry.http_statuses)


DOCUMENTS = [
    DocumentSummary(document_id="doc-a", filename="a.pdf"),
    DocumentSummary(document_id="doc-b", filename="b.pdf"),
]


async def test_validation_error_raises_router_unavailable() -> None:
    """A response that does not match RouteAnswers raises in the SDK, and the routing fails."""
    error = ValueError("answers.query_type: field required")
    with pytest.raises(RouterUnavailable):
        await classify_question(FakeClient(error=error), "m", "Q?", DATASETS)


async def test_multihop_yes_is_hybrid_with_the_graph_turned_up() -> None:
    """2026-12-08: multihop is its own yes/no choice; "yes" on hybrid sets the flag."""
    client = FakeClient(query_type="hybrid", multihop="yes")
    decision = await classify_question(client, "m", "Who and where?", DATASETS, DOCUMENTS)
    assert set(criteria(client, "multihop")) == {"no", "yes"}
    assert "multihop" not in criteria(client)
    assert (decision.route, decision.multihop) == ("hybrid", True)


async def test_whole_document_yes_with_one_named_document_is_a_summary() -> None:
    """2026-12-09: a broad question about one named document goes to the SummaryIndex."""
    client = FakeClient(query_type="hybrid", document="1", whole_document="yes")
    decision = await classify_question(client, "m", "How does it work?", [], DOCUMENTS)
    assert set(criteria(client, "whole_document")) == {"no", "yes"}
    assert "whole_document" not in criteria(client)
    assert (decision.route, decision.document_number) == ("summary", 1)
    for answers in (
        {"document": "1", "whole_document": "no"}, {"document": "0", "whole_document": "yes"},
        {"document": None, "whole_document": "yes"},
    ):
        other = FakeClient(query_type="hybrid", **answers)
        assert (await classify_question(other, "m", "Q?", [], DOCUMENTS)).route == "hybrid"


async def test_off_topic_is_offered_and_a_confident_choice_is_refused() -> None:
    """2026-12-08 (owner): off_topic is a route label; a confident choice is refused unsearched."""
    client = FakeClient(query_type="off_topic", confidence=0.95)
    decision = await classify_question(client, "m", "Give me a cake recipe.", DATASETS, DOCUMENTS)
    assert "off_topic" in criteria(client)
    assert decision.route == "off_topic"


async def test_unsure_off_topic_choice_goes_to_document_search() -> None:
    """An off_topic choice below the floor is hybrid, so a real question is never refused unread."""
    client = FakeClient(query_type="off_topic", confidence=0.85)
    decision = await classify_question(
        client, "m", "Which station is next to Woodham?", DATASETS, DOCUMENTS
    )
    assert decision.route == "hybrid"
