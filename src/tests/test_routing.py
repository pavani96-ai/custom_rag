"""Tests for the decision-model router: route labels, table and document numbers, failures.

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
        confidence: float = 0.9, join_dataset: str | None = None, multihop: str | None = None,
    ) -> None:
        self.query_type = query_type
        self.dataset = dataset
        self.document = document
        self.join_dataset = join_dataset
        self.multihop = multihop
        self.confidence = confidence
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
            query_type=_choice(self.query_type, self.confidence),
            dataset=_choice(self.dataset, 0.8) if self.dataset is not None else None,
            document=_choice(self.document, 0.8) if self.document is not None else None,
            join_dataset=_optional(self.join_dataset), multihop=_optional(self.multihop),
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
    decision = classify_question(
        FakeClient(query_type="multistep"), "m", "A and B?", DATASETS, DOCUMENTS
    )
    assert decision.route == "multistep"
    assert decision.dataset_number is None


@pytest.mark.parametrize("removed", ["graph", "mixed"])
def test_removed_routes_are_an_invalid_answer(
    monkeypatch: pytest.MonkeyPatch, removed: str,
) -> None:
    """graph and mixed are no longer routes: either choice raises, logged, never hybrid search."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        classify_question(FakeClient(query_type=removed), "m", "Q?", DATASETS)
    assert events == [("router_route_unknown", {"choice": removed})]


def test_sql_route_takes_the_chosen_table() -> None:
    """A sql choice with a valid table number returns that table."""
    decision = classify_question(FakeClient(query_type="sql", dataset="2"), "m", "Ages?", DATASETS)
    assert decision.route == "sql"
    assert decision.dataset_number == 2
    assert table_for(decision, DATASETS) == "d_bbb"


def test_sql_with_unknown_table_raises_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A table number outside the list is an invalid answer, and the log says why."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        classify_question(FakeClient(query_type="sql", dataset="9"), "m", "Ages?", DATASETS)
    assert events == [("router_table_unknown", {"dataset_count": 2, "choice": "9"})]


def test_sql_without_table_answer_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sql choice with no table answer is an invalid answer."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        classify_question(FakeClient(query_type="sql"), "m", "Ages?", DATASETS)
    assert events == [("router_table_unknown", {"dataset_count": 2, "choice": None})]


def test_unknown_query_type_raises_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A label outside the offered routes is an invalid answer, and the log names the label."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        classify_question(FakeClient(query_type="multiquery"), "m", "Q?", DATASETS)
    assert events == [("router_route_unknown", {"choice": "multiquery"})]


def test_model_error_raises_router_unavailable() -> None:
    """A call that still fails after the SDK's retries raises; it is never hybrid search."""
    with pytest.raises(RouterUnavailable):
        classify_question(FakeClient(error=RuntimeError("down")), "m", "Q?", DATASETS)


def test_decision_model_needs_a_key() -> None:
    """Without an API key no client is built (the question then fails with 503)."""
    settings = get_settings().model_copy(update={"typesafe_api_key": SecretStr("")})
    assert typesafe.build_decision_client(settings) is None


def test_decision_model_client_is_built_with_a_key() -> None:
    """With a key, a client is built for the configured router model."""
    settings = get_settings().model_copy(
        update={"typesafe_api_key": SecretStr("test-key"), "typesafe_router_model": "jev-latest"}
    )
    assert typesafe.build_decision_client(settings) is not None


def test_decision_client_retries_a_busy_router_from_settings(monkeypatch) -> None:
    """The client's retry policy takes its retries and backoff from settings."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(typesafe, "TypeSafeClient", lambda **kwargs: seen.update(kwargs))
    settings = get_settings().model_copy(
        update={
            "typesafe_api_key": SecretStr("test-key"), "router_max_retries": 4,
            "router_backoff_initial_s": 1.0, "router_backoff_max_s": 8.0,
        }
    )
    typesafe.build_decision_client(settings)
    retry = seen["retry"]
    assert (retry.max_retries, retry.backoff_initial, retry.backoff_max) == (4, 1.0, 8.0)
    assert {429, 503}.issubset(retry.http_statuses)


def test_route_decision_has_no_query_text() -> None:
    """The decision carries labels, a table number, and a reason, and no query text."""
    assert set(RouteDecision.model_fields) == {
        "route", "dataset_number", "join_dataset_number", "document_number", "confidence",
        "reason", "multihop", "spread",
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
    assert set(criteria(client)) == {"hybrid", "summary", "broad", "off_topic"}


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
    assert set(offered) == {"0", "1", "3"}
    assert (decision.route, decision.document_number) == ("summary", 3)


def test_broad_choice_is_spread_search() -> None:
    """A broad choice is hybrid with spread search; the community route was removed (2026-12-08)."""
    decision = classify_question(FakeClient(query_type="broad"), "m", "Q?", DATASETS, DOCUMENTS)
    assert (decision.route, decision.spread) == ("hybrid", True)
    assert decision.dataset_number is None and decision.document_number is None


def test_no_document_choice_names_none_and_no_section_choice_is_asked() -> None:
    """Document "0" names no document; the section choice was removed (owner, 2026-12-08)."""
    client = FakeClient(query_type="hybrid", document="0")
    decision = classify_question(client, "m", "Which works does it cite?", [], DOCUMENTS)
    assert decision.document_number is None
    assert set(client.calls[0]["questions"]) == {"query_type", "document", "multihop"}
    client = FakeClient(query_type="hybrid", document="2")
    decision = classify_question(client, "m", "What does b.pdf say?", [], DOCUMENTS)
    assert decision.document_number == 2


def test_validation_error_raises_router_unavailable() -> None:
    """A response that does not match RouteAnswers raises in the SDK, and the routing fails."""
    error = ValueError("answers.query_type: field required")
    with pytest.raises(RouterUnavailable):
        classify_question(FakeClient(error=error), "m", "Q?", DATASETS)


def test_request_sends_typed_choices_and_the_response_model() -> None:
    """One route choice plus the table choice, as Choice objects, parsed into RouteAnswers."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "jev-latest", "What is ReLU?", DATASETS)
    call = client.calls[0]
    assert call["state"] == "What is ReLU?"
    assert call["model"] == "jev-latest"
    assert call["response_model"] is RouteAnswers
    assert set(call["questions"]) == {"query_type", "dataset", "join_dataset"}
    assert all(isinstance(q, Choice) for q in call["questions"].values())
    # Tables only: multistep (document + table) is not offered (owner, 2026-12-08).
    assert set(criteria(client)) == {"hybrid", "sql", "broad", "off_topic"}
    assert set(criteria(client, "dataset")) == {"1", "2"}
    assert set(criteria(client, "join_dataset")) == {"0", "1", "2"}


def test_multihop_yes_is_hybrid_with_the_graph_turned_up() -> None:
    """2026-12-08: multihop is its own yes/no choice; "yes" on hybrid sets the flag."""
    client = FakeClient(query_type="hybrid", multihop="yes")
    decision = classify_question(client, "m", "Who and where?", DATASETS, DOCUMENTS)
    assert set(criteria(client, "multihop")) == {"no", "yes"}
    assert "multihop" not in criteria(client)
    assert (decision.route, decision.multihop) == ("hybrid", True)


@pytest.mark.parametrize(("label", "answer"), [("hybrid", "no"), ("multistep", "yes")])
def test_multihop_flag_is_set_only_by_yes_on_hybrid(label: str, answer: str) -> None:
    """A "no", or a "yes" on a route other than hybrid, leaves the graph flag off."""
    client = FakeClient(query_type=label, multihop=answer)
    assert classify_question(client, "m", "Q?", DATASETS, DOCUMENTS).multihop is False


def test_old_multihop_label_is_an_invalid_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """multihop is no longer a route label: the choice is unknown, logged, and raised."""
    events = capture_warnings(monkeypatch)
    with pytest.raises(RouterAnswerInvalid):
        classify_question(FakeClient(query_type="multihop"), "m", "Q?", [], DOCUMENTS)
    assert events == [("router_route_unknown", {"choice": "multihop"})]


def test_multihop_choice_is_asked_only_with_text_documents() -> None:
    """Tables only: no multihop choice (there is no text to link)."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "m", "Total revenue?", DATASETS)
    assert "multihop" not in client.calls[0]["questions"]


def test_unsure_off_topic_with_multihop_yes_keeps_the_graph_flag() -> None:
    """An off_topic guess below the floor is hybrid and still reads the multihop choice."""
    client = FakeClient(query_type="off_topic", confidence=0.6, multihop="yes")
    decision = classify_question(client, "m", "Why did Cayley lie?", [], DOCUMENTS)
    assert (decision.route, decision.multihop) == ("hybrid", True)


def test_route_probabilities_are_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every label's probability is logged with the decision, to trace a low confidence."""
    events: list[dict] = []
    monkeypatch.setattr(classifier.logger, "info", lambda event, **fields: events.append(fields))
    classify_question(FakeClient(query_type="hybrid", confidence=0.7), "m", "Q?", [], DOCUMENTS)
    assert events[0]["probabilities"] == {"hybrid": 0.7}


def test_route_criteria_name_table_files_without_columns() -> None:
    """The route choice names table files only; the columns are in the table choice."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "jev-latest", "Revenue in Q3?", DATASETS, DOCUMENTS)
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


def test_broad_route_is_always_offered() -> None:
    """2026-12-08: broad is a router choice; it marks a question for spread search."""
    client = FakeClient()
    classify_question(client, "m", "Q?", DATASETS, DOCUMENTS)
    assert "several documents" in criteria(client)["broad"]


def test_off_topic_is_offered_and_a_confident_choice_is_refused() -> None:
    """2026-12-08 (owner): off_topic is a route label; a confident choice is refused unsearched."""
    client = FakeClient(query_type="off_topic", confidence=0.95)
    decision = classify_question(client, "m", "Give me a cake recipe.", DATASETS, DOCUMENTS)
    assert "off_topic" in criteria(client)
    assert decision.route == "off_topic"


def test_unsure_off_topic_choice_goes_to_document_search() -> None:
    """An off_topic choice below the floor is hybrid, so a real question is never refused unread."""
    client = FakeClient(query_type="off_topic", confidence=0.85)
    decision = classify_question(
        client, "m", "Which station is next to Woodham?", DATASETS, DOCUMENTS
    )
    assert decision.route == "hybrid"


def test_off_topic_criterion_lists_the_text_documents() -> None:
    """Each choice is judged on its own, so off_topic itself names the documents (not tables)."""
    client = FakeClient(query_type="hybrid")
    classify_question(client, "m", "Q?", DATASETS, DOCUMENTS)
    off_topic = criteria(client)["off_topic"]
    assert all(d.filename in off_topic for d in DOCUMENTS)
    assert "sales.xlsx" not in off_topic


def test_multistep_needs_text_documents_and_tables() -> None:
    """multistep (document + table) is offered only when the collection has both."""
    both, tables = FakeClient(query_type="hybrid"), FakeClient(query_type="hybrid")
    classify_question(both, "m", "Q?", DATASETS, DOCUMENTS)
    classify_question(tables, "m", "Q?", DATASETS)
    assert "multistep" in criteria(both)
    assert "multistep" not in criteria(tables)


def test_join_choice_is_asked_only_with_two_tables() -> None:
    """One table: no join choice."""
    client = FakeClient(query_type="sql", dataset="1")
    classify_question(client, "m", "Total?", DATASETS[:1])
    assert "join_dataset" not in client.calls[0]["questions"]


@pytest.mark.parametrize(("join", "expected"), [("2", 2), ("0", None), ("1", None), ("9", None)])
def test_sql_decision_carries_a_valid_join_table(join: str, expected: int | None) -> None:
    """A join names another listed table; "0", the main table, or an unknown number gives none."""
    client = FakeClient(query_type="sql", dataset="1", join_dataset=join)
    decision = classify_question(client, "m", "Revenue per patient age?", DATASETS)
    assert (decision.route, decision.join_dataset_number) == ("sql", expected)
