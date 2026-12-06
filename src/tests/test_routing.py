"""Tests for the decision-model router: query types, table numbers, decomposition, fallbacks.

The TypeSafe client is a fake. No provider calls are made.
"""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from app.config.settings import get_settings
from app.rag.providers import typesafe
from app.rag.routing import classifier
from app.rag.routing.classifier import classify_question, table_for
from app.schema.models import DatasetSummary, DocumentSummary, RouteDecision

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    ),
    DatasetSummary(
        table_name="d_bbb", sheet_name="Patients", filename="records.json", columns=["id", "age"]
    ),
]


class FakeClient:
    """Stands in for the TypeSafe client. Returns the configured answers."""

    def __init__(
        self,
        query_type: str | None = "hybrid",
        dataset: str | None = None,
        whole_document: float | None = 1.0,
        error: Exception | None = None,
        document: str | None = None,
        multihop: float | None = None,
        needs_table: float | None = None,
    ) -> None:
        self.multihop = multihop
        self.needs_table = needs_table
        self.query_type = query_type
        self.dataset = dataset
        self.document = document
        self.whole_document = whole_document
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def system_one(self, state: str, questions: dict, model: str | None = None) -> Any:
        """Record the request and return a response with the configured answers."""
        self.calls.append({"state": state, "questions": questions, "model": model})
        if self.error is not None:
            raise self.error
        answers = {}
        if self.query_type is not None:
            answers["query_type"] = SimpleNamespace(
                type="choice", choice=self.query_type, confidence=0.9
            )
        if self.dataset is not None:
            answers["dataset"] = SimpleNamespace(type="choice", choice=self.dataset, confidence=0.8)
        if self.document is not None:
            answers["document"] = SimpleNamespace(
                type="choice", choice=self.document, confidence=0.8
            )
        if self.whole_document is not None:
            answers["whole_document"] = SimpleNamespace(type="noul", noul=self.whole_document)
        if self.multihop is not None:
            answers["multihop"] = SimpleNamespace(type="noul", noul=self.multihop)
        if self.needs_table is not None:
            answers["needs_table"] = SimpleNamespace(type="noul", noul=self.needs_table)
        return SimpleNamespace(model=model, answers=answers)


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
def test_removed_routes_fall_back_to_hybrid(
    monkeypatch: pytest.MonkeyPatch, removed: str
) -> None:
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
    """A label outside the four routes falls back to hybrid, and the log names the label."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type="multiquery"), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_route_unknown", {"choice": "multiquery"})]


def test_response_without_type_answer_falls_back_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A response with no query type answer falls back to hybrid, and the log says so."""
    events = capture_warnings(monkeypatch)
    decision = classify_question(FakeClient(query_type=None), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"
    assert events == [("router_output_invalid", {"output_type": "SimpleNamespace"})]


def test_model_error_falls_back_to_hybrid() -> None:
    """A failing model call falls back to hybrid search instead of failing the turn."""
    decision = classify_question(FakeClient(error=RuntimeError("down")), "m", "Q?", DATASETS)
    assert decision.route == "hybrid"


def test_request_sends_only_the_question_and_fixed_labels() -> None:
    """The model gets the question text and fixed labels. It never gets a query to write."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "What is ReLU?", DATASETS)
    call = client.calls[0]
    assert call["state"] == "What is ReLU?"
    assert call["model"] == "jev-latest"
    assert set(call["questions"]["query_type"]["criteria"]) == {
        "hybrid",
        "sql",
        "summary",
        "multistep",
    }
    assert set(call["questions"]["dataset"]["criteria"]) == {"1", "2"}
    assert call["questions"]["whole_document"]["type"] == "noul"
    assert "needs_decomposition" not in call["questions"]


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
        "route",
        "dataset_number",
        "document_number",
        "confidence",
        "reason",
        "multihop",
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


@pytest.mark.parametrize("score", [0.2, None])
def test_summary_without_whole_document_intent_becomes_hybrid(
    monkeypatch: pytest.MonkeyPatch, score: float | None
) -> None:
    """A fact question about a named document is searched, not summarized, and the log says so."""
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        classifier.logger, "info", lambda event, **details: events.append((event, details))
    )
    client = FakeClient(query_type="summary", document="1", whole_document=score)
    question = "What examples does the guide give for IBAN data?"
    decision = classify_question(client, "jev-latest", question, [], DOCUMENTS)
    assert decision.route == "hybrid"
    assert decision.document_number is None
    assert ("router_summary_downgraded", {"whole_document": score}) in events


def test_summary_with_whole_document_intent_stays_summary() -> None:
    """A score of 0.5 or more keeps the summary route and its document."""
    client = FakeClient(query_type="summary", document="1", whole_document=0.5)
    decision = classify_question(client, "jev-latest", "Give me an overview of a", [], DOCUMENTS)
    assert decision.route == "summary"
    assert decision.document_number == 1


def test_document_only_collection_is_routed_without_sql() -> None:
    """A collection with documents but no tables is routed, and sql is not offered."""
    client = FakeClient(query_type="summary", document="1")
    classify_question(client, "jev-latest", "Summarize a", [], DOCUMENTS)
    criteria = client.calls[0]["questions"]["query_type"]["criteria"]
    assert set(criteria) == {"hybrid", "summary", "multistep"}


def test_empty_collection_skips_the_decision_model() -> None:
    """With no tables and no documents, the model is not called and the route is hybrid."""
    client = FakeClient(query_type="summary", document="1")
    decision = classify_question(client, "jev-latest", "Summarize", [], [])
    assert decision.route == "hybrid"
    assert client.calls == []


def test_table_routes_name_the_tables_and_their_columns() -> None:
    """The route question lists each table's file and columns, never its internal name."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "jev-latest", "Revenue in Q3?", DATASETS)
    criteria = client.calls[0]["questions"]["query_type"]["criteria"]
    for route in ("sql", "multistep"):
        assert "sales.xlsx (item, revenue)" in criteria[route]
        assert "records.json (id, age)" in criteria[route]
    assert "Tables here" not in criteria["hybrid"]
    assert "d_aaa" not in str(criteria)


def test_percent_change_and_share_belong_to_one_table_query() -> None:
    """A percent change or share one query can compute is sql, not several multistep results."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "jev-latest", "Change from May to June?", DATASETS)
    criteria = client.calls[0]["questions"]["query_type"]["criteria"]
    assert "percent change, ratio, or share" in criteria["sql"]
    assert "several calculations" not in criteria["multistep"]


def test_table_columns_are_cut_to_the_limit() -> None:
    """A table with very many columns does not flood the route criteria."""
    wide = DatasetSummary(
        table_name="d_ccc",
        sheet_name="S",
        filename="wide.csv",
        columns=[f"c{n}" for n in range(500)],
    )
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "Q?", [wide])
    sql = client.calls[0]["questions"]["query_type"]["criteria"]["sql"]
    assert len(sql) < len(classifier.ROUTE_CRITERIA["sql"]) + classifier.MAX_TABLE_COLUMN_CHARS + 40


def test_document_only_collection_lists_no_tables() -> None:
    """Without tables, no criteria mention tables."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "What is ReLU?", [], DOCUMENTS)
    criteria = client.calls[0]["questions"]["query_type"]["criteria"]
    assert "Tables here" not in str(criteria)


def test_multistep_without_a_table_becomes_hybrid_with_multihop() -> None:
    """A document-only multistep question uses hybrid search with the graph turned up."""
    client = FakeClient(query_type="multistep", multihop=0.9, needs_table=0.1)
    decision = classify_question(client, "m", "Who found it and where were they later?", DATASETS)
    assert (decision.route, decision.multihop) == ("hybrid", True)


def test_multistep_that_needs_a_table_keeps_the_planner() -> None:
    """A question that needs a table stays multistep (planner and executor)."""
    client = FakeClient(query_type="multistep", multihop=0.9, needs_table=0.9)
    decision = classify_question(client, "m", "Top revenue and the plot?", DATASETS)
    assert (decision.route, decision.multihop) == ("multistep", True)


def test_missing_multihop_answers_keep_the_route_and_leave_the_graph_off() -> None:
    """With no multihop or table answer, nothing changes."""
    decision = classify_question(FakeClient(query_type="multistep"), "m", "A and B?", DATASETS)
    assert (decision.route, decision.multihop) == ("multistep", False)


def test_hybrid_multihop_question_is_flagged() -> None:
    """A hybrid question that links facts across the text carries the multihop flag."""
    client = FakeClient(query_type="hybrid", multihop=0.8)
    assert classify_question(client, "m", "Link A to B?", DATASETS).multihop is True
    assert classify_question(FakeClient(multihop=0.2), "m", "Why?", DATASETS).multihop is False
