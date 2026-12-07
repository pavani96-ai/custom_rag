"""Tests for the decision-model router: route labels, table and document numbers, fallbacks.

The TypeSafe client is a fake. No provider calls are made.
"""

from typing import Any

import pytest
from pydantic import SecretStr
from typesafe_sdk import Choice, ChoiceAnswer, Usage

from app.config.settings import get_settings
from app.rag.prompts.prompts import ROUTE_CRITERIA
from app.rag.providers import typesafe
from app.rag.routing import classifier
from app.rag.routing.classifier import classify_question, table_for
from app.schema.models import (
    DatasetSummary,
    DocumentSummary,
    RouteAnswers,
    RouteDecision,
)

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
    ) -> None:
        self.query_type = query_type
        self.dataset = dataset
        self.document = document
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def system_one(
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
            query_type=_choice(self.query_type),
            dataset=_choice(self.dataset, 0.8) if self.dataset is not None else None,
            document=_choice(self.document, 0.8) if self.document is not None else None,
        )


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


def test_no_tables_skips_the_model() -> None:
    """Without tables the model is not called, and the question is answered by hybrid search."""
    client = FakeClient(query_type="sql", dataset="1")
    decision = classify_question(client, "jev-latest", "How many?", [])
    assert decision.route == "hybrid"
    assert client.calls == []


def test_hybrid_route_passes_through() -> None:
    """A hybrid choice is returned without a table number."""
    decision = classify_question(FakeClient(query_type="hybrid"), "m", "Why?", DATASETS)
    assert decision.route == "hybrid"
    assert decision.dataset_number is None


def test_multistep_route_passes_through() -> None:
    """A multistep choice is returned as chosen, for plan-and-execute, with no table number."""
    decision = classify_question(FakeClient(query_type="multistep"), "m", "A and B?", DATASETS)
    assert decision.route == "multistep"
    assert decision.dataset_number is None


@pytest.mark.parametrize("removed", ["graph", "mixed"])
def test_removed_routes_fall_back_to_hybrid(monkeypatch: pytest.MonkeyPatch, removed: str) -> None:
    """graph and mixed are no longer routes, so either choice falls back to hybrid and is logged."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type=removed), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_route_unknown", {"choice": removed})]


def test_sql_route_takes_the_chosen_table() -> None:
    """A sql choice with a valid table number returns that table."""
    decision = classify_question(FakeClient(query_type="sql", dataset="2"), "m", "Ages?", DATASETS)
    assert decision.route == "sql"
    assert decision.dataset_number == 2
    assert table_for(decision, DATASETS) == "d_bbb"


def test_sql_with_unknown_table_falls_back_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A table number outside the list falls back to hybrid, and the log says why."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type="sql", dataset="9"), "m", "Ages?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_table_unknown", {"dataset_count": 2, "choice": "9"})]


def test_sql_without_table_answer_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sql choice with no table answer falls back to hybrid."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type="sql"), "m", "Ages?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_table_unknown", {"dataset_count": 2, "choice": None})]


def test_unknown_query_type_falls_back_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A label outside the offered routes falls back to hybrid, and the log names the label."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type="multiquery"), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_route_unknown", {"choice": "multiquery"})]


def test_model_error_falls_back_to_hybrid() -> None:
    """A failing model call falls back to hybrid search instead of failing the turn."""
    decision = classify_question(FakeClient(error=RuntimeError("down")), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"


def test_decision_model_needs_a_key() -> None:
    """Without an API key no client is built, so routing falls back to hybrid."""
    settings = get_settings().model_copy(update={"typesafe_api_key": SecretStr("")})
    assert typesafe.build_decision_client(settings) is None


def test_decision_model_client_is_built_with_a_key() -> None:
    """With a key, a client is built for the configured router model."""
    settings = get_settings().model_copy(
        update={"typesafe_api_key": SecretStr("test-key"), "typesafe_router_model": "jev-latest"}
    )
    assert typesafe.build_decision_client(settings) is not None


def test_route_decision_has_no_query_text() -> None:
    """The decision carries labels, a table number, and a reason, and no query text."""
    assert set(RouteDecision.model_fields) == {
        "route", "dataset_number", "document_number", "confidence", "reason", "multihop",
    }


DOCUMENTS = [
    DocumentSummary(document_id="doc-a", filename="a.pdf"),
    DocumentSummary(document_id="doc-b", filename="b.pdf"),
]


def test_summary_route_names_a_document_by_number() -> None:
    """The router names the document a summary covers, using its 1-based number."""
    client = FakeClient(query_type="summary", document="2")
    decision = classify_question(client, "jev-latest", "Summarize b", [], DOCUMENTS)
    assert decision.route == "summary"
    assert decision.document_number == 2
    assert "document" in client.calls[0]["questions"]
    assert "dataset" not in client.calls[0]["questions"]


def test_summary_route_without_a_document_has_no_number() -> None:
    """A summary the router cannot tie to one document has no document number."""
    client = FakeClient(query_type="summary", document=None)
    decision = classify_question(client, "jev-latest", "Summarize", [], DOCUMENTS)
    assert decision.route == "summary"
    assert decision.document_number is None


def test_document_only_collection_is_routed_without_sql() -> None:
    """A collection with documents but no tables is routed, and sql is not offered."""
    client = FakeClient(query_type="summary", document="1")
    classify_question(client, "jev-latest", "Summarize a", [], DOCUMENTS)
    assert set(criteria(client)) == {"hybrid", "multihop", "summary"}


def test_empty_collection_skips_the_decision_model() -> None:
    """With no tables and no documents, the model is not called and the route is hybrid."""
    client = FakeClient(query_type="summary", document="1")
    decision = classify_question(client, "jev-latest", "Summarize", [], [])
    assert decision.route == "hybrid"
    assert client.calls == []


def test_document_only_collection_lists_no_tables() -> None:
    """Without tables, no criteria mention tables."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "What is ReLU?", [], DOCUMENTS)
    assert "Tables" not in str(criteria(client))


@pytest.mark.parametrize("filename", ["sales.csv", "Book.XLSX", "rows.json"])
def test_a_table_file_is_never_offered_for_summary(filename: str) -> None:
    """Owner (2026-12-07): tables are never summarized; with only table files, no summary."""
    documents = [DocumentSummary(document_id="doc-t", filename=filename)]
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "jev-latest", f"Summarize {filename}", DATASETS, documents)
    assert "summary" not in criteria(client)
    assert "document" not in client.calls[0]["questions"]


def test_document_choice_skips_table_files_and_keeps_numbers() -> None:
    """Text documents keep their list numbers; a table file between them is left out."""
    documents = [
        DocumentSummary(document_id="a", filename="paper.pdf"),
        DocumentSummary(document_id="t", filename="sales.csv"),
        DocumentSummary(document_id="b", filename="notes.txt"),
    ]
    client = FakeClient(query_type="summary", document="3")
    decision = classify_question(client, "jev-latest", "Summarize notes.txt", [], documents)
    offered = criteria(client, "document")
    assert set(offered) == {"1", "3"}
    assert (decision.route, decision.document_number) == ("summary", 3)


def test_broad_choice_is_kept_when_enabled() -> None:
    """A broad choice stays broad (no table or document number) when the route is offered."""
    decision = classify_question(
        FakeClient(query_type="broad"), "m", "Main themes?", DATASETS, DOCUMENTS, broad=True
    )
    assert decision.route == "broad"
    assert decision.dataset_number is None and decision.document_number is None


def test_broad_choice_falls_back_when_not_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the route off, a broad answer is unknown and the question uses hybrid search."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type="broad"), "m", "Q?", DATASETS, DOCUMENTS)
    assert decision.route == "hybrid"
    assert events == [("router_route_unknown", {"choice": "broad"})]


def test_validation_error_falls_back_to_hybrid() -> None:
    """A response that does not match RouteAnswers raises in the SDK; routing uses hybrid."""
    error = ValueError("answers.query_type: field required")
    assert classify_question(FakeClient(error=error), "m", "Q?", DATASETS).route == "hybrid"


def test_request_sends_typed_choices_and_the_response_model() -> None:
    """One route choice plus the table choice, as Choice objects, parsed into RouteAnswers."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "What is ReLU?", DATASETS)
    call = client.calls[0]
    assert call["state"] == "What is ReLU?"
    assert call["model"] == "jev-latest"
    assert call["response_model"] is RouteAnswers
    assert set(call["questions"]) == {"query_type", "dataset"}
    assert all(isinstance(q, Choice) for q in call["questions"].values())
    assert set(criteria(client)) == {"hybrid", "multihop", "sql", "multistep"}  # no text docs
    assert set(criteria(client, "dataset")) == {"1", "2"}


def test_multihop_label_is_hybrid_with_the_graph_turned_up() -> None:
    """Facts linked across documents, no table: hybrid search with the multihop flag."""
    decision = classify_question(FakeClient(query_type="multihop"), "m", "Who and where?", DATASETS)
    assert (decision.route, decision.multihop) == ("hybrid", True)


@pytest.mark.parametrize("label", ["hybrid", "multistep"])
def test_other_labels_leave_the_graph_flag_off(label: str) -> None:
    """Only the multihop label sets the flag."""
    assert classify_question(FakeClient(query_type=label), "m", "Q?", DATASETS).multihop is False


def test_route_criteria_name_table_files_without_columns() -> None:
    """The route choice names table files only; the columns are in the table choice."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "jev-latest", "Revenue in Q3?", DATASETS)
    routes = criteria(client)
    for label in ("sql", "multistep"):
        assert "Tables: sales.xlsx, records.json" in routes[label]
        assert "revenue" not in routes[label]
    assert "Tables" not in routes["hybrid"]
    assert "item, revenue" in criteria(client, "dataset")["1"]
    assert "d_aaa" not in str(routes) + str(criteria(client, "dataset"))


def test_table_columns_are_cut_to_the_limit() -> None:
    """A table with very many columns does not flood the table choice."""
    columns = [f"c{n}" for n in range(500)]
    wide = DatasetSummary(table_name="d_ccc", sheet_name="S", filename="wide.csv", columns=columns)
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "Q?", [wide])
    assert len(criteria(client, "dataset")["1"]) < classifier.MAX_TABLE_COLUMN_CHARS + 60


def test_summary_criteria_exclude_table_files() -> None:
    """The router is told a table file is never summarized."""
    assert "never a table file" in ROUTE_CRITERIA["summary"]


def test_broad_route_is_offered_only_when_enabled() -> None:
    """The broad route is a choice only when the caller turns it on (GRAPH_BROAD_ROUTE)."""
    off, on = FakeClient(), FakeClient()
    classify_question(off, "m", "Q?", DATASETS, DOCUMENTS)
    classify_question(on, "m", "Q?", DATASETS, DOCUMENTS, broad=True)
    assert "broad" not in criteria(off)
    assert "themes" in criteria(on)["broad"]
