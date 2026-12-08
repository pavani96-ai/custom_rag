"""Tests for routing answers to the table, multistep, or document pipelines.

No provider calls: the decision model, tables, search, and generation are fakes.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from route_patches import patch_routes

from app.api import question_router
from app.config.settings import get_settings
from app.rag.routing.classifier import RouterAnswerInvalid, RouterUnavailable
from app.rag.routing.datasets import table_aliases
from app.rag.services import multistep_pipeline, sql_pipeline
from app.schema.models import (
    Answer,
    CitedPassage,
    DatasetSummary,
    Passage,
    PlanStep,
    QueryPlan,
    RouteDecision,
    SearchIn,
    StepInput,
)

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    )
]


def document_answer(text: str) -> Answer:
    """Return a document answer."""
    return Answer(answer=text, sources=[], retrieved_contexts=None)


def call_router(
    monkeypatch: Any, decision: RouteDecision, *, datasets: list[DatasetSummary] | None = None,
    table: Any = None, documents: Any = None, client: Any = "configured",
    include_contexts: bool = False,
) -> Answer:
    """Call answer_routed with the decision and each pipeline replaced by a fake."""
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: datasets or DATASETS)
    patch_routes(monkeypatch, "build_decision_client",
        lambda settings: object() if client == "configured" else None,
    )
    patch_routes(monkeypatch, "classify_question", lambda *args, **kwargs: decision)
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "build_plan_llm", _PlanLLM.build)
    patch_routes(monkeypatch, "answer_from_dataset",
        table or (lambda **kwargs: _Table("12 from the table")),
    )
    patch_routes(monkeypatch, "answer_documents",
        documents
        or (lambda c, e, i, body, inc, s, **_: document_answer(f"docs: {body.query}")),
    )
    return question_router.answer_routed(
        db=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Total revenue?"),
        include_contexts=include_contexts,
        settings=get_settings(),
    )


class _PlanLLM:
    """A plan-and-execute model that records each thinking level it was built with."""

    levels: list[str] = []

    @classmethod
    def build(
        cls, settings: Any, level: str, model: str = "", timeout_ms: int | None = None
    ) -> "_PlanLLM":
        """Record the level and return a model that echoes a fixed reply."""
        cls.levels.append(level)
        return cls()

    def complete(self, prompt: str) -> Any:
        """Return a reply with the extracted value or final answer."""
        return type("Reply", (), {"text": "SYN-1"})()


class _Table:
    """A table result with the answer text, as answer_from_dataset returns it."""

    def __init__(self, answer: str, value: Any = None) -> None:
        self.answer = answer
        self.value = value


def test_hybrid_route_uses_document_answer(monkeypatch: Any) -> None:
    """A hybrid decision returns the document answer, labeled hybrid."""
    answer = call_router(monkeypatch, RouteDecision(route="hybrid"))
    assert answer.answer == "docs: Total revenue?"
    assert answer.route == "hybrid"


def test_sql_route_uses_the_table_answer(monkeypatch: Any) -> None:
    """A sql decision returns the table answer, with no passage sources."""
    answer = call_router(monkeypatch, RouteDecision(route="sql", dataset_number=1))
    assert answer.answer == "12 from the table"
    assert answer.sources == []
    assert answer.route == "sql"


def _no_documents(*args: Any) -> Answer:
    """Document search must not run for a table question."""
    raise AssertionError("document search ran")


def test_failed_table_is_a_502_never_a_document_answer(monkeypatch: Any) -> None:
    """If the table query fails, /ask reports a 502 naming the file; documents are not searched."""

    def broken(**kwargs: Any) -> None:
        raise RuntimeError("code failed")

    decision = RouteDecision(route="sql", dataset_number=1)
    with pytest.raises(HTTPException) as caught:
        call_router(monkeypatch, decision, table=broken, documents=_no_documents)
    assert caught.value.status_code == 502
    assert "sales.xlsx" in str(caught.value.detail)
    assert "d_aaa" not in str(caught.value.detail)


def test_sql_route_with_no_table_named_uses_the_only_table(monkeypatch: Any) -> None:
    """With one table in the collection, a sql decision without a table number uses it."""
    answer = call_router(monkeypatch, RouteDecision(route="sql"), documents=_no_documents)
    assert answer.answer == "12 from the table"
    assert answer.route == "sql"


def test_sql_route_with_no_table_named_asks_which_table(monkeypatch: Any) -> None:
    """With several tables and none named, the answer lists them by file, not stored name."""
    second = DatasetSummary(
        table_name="d_bbb", sheet_name="Feb", filename="costs.csv", columns=["item", "cost"]
    )
    answer = call_router(
        monkeypatch, RouteDecision(route="sql"), datasets=[*DATASETS, second],
        documents=_no_documents,
    )
    assert answer.answer.startswith(sql_pipeline.NAME_A_TABLE)
    assert "1. sales.xlsx (Jan)" in answer.answer and "2. costs.csv (Feb)" in answer.answer
    assert "d_aaa" not in answer.answer


def test_multistep_route_uses_the_multistep_pipeline(monkeypatch: Any) -> None:
    """A multistep decision goes to plan-and-execute, not to plain document search."""
    seen: list[str] = []
    patch_routes(monkeypatch, "answer_multistep",
        lambda *args: seen.append("multistep") or document_answer("combined"),
    )
    answer = call_router(monkeypatch, RouteDecision(route="multistep"))
    assert seen == ["multistep"]
    assert answer.answer == "combined"
    assert answer.route == "multistep"


def cited_answer(text: str) -> Answer:
    """Return a document answer with one cited passage, as a found answer has."""
    passage = Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="guide.pdf", page=1, text="t", score=1.0
    )
    source = CitedPassage(source_id=1, passage=passage, rerank_score=0.9)
    return Answer(answer=text, sources=[source], retrieved_contexts=None)


def bridge_plan() -> QueryPlan:
    """Step 1 finds a patient in table 1; step 2 looks that patient up in the documents."""
    return QueryPlan(
        steps=[
            PlanStep(id=1, question="Top patient?", source="table", table_number=1),
            PlanStep(
                id=2, question="Category for {patient}?", source="documents", depends_on=[1],
                inputs=[StepInput(name="patient", step=1)],
            ),
        ]
    )


def run_plan_route(
    monkeypatch: Any, plan: QueryPlan, table: Any, documents: Any
) -> tuple[Answer, list[Any]]:
    """Route a multistep question through a fixed plan; return the answer and step results."""
    seen: list[Any] = []
    patch_routes(monkeypatch, "plan_question", lambda *args: plan)
    patch_routes(monkeypatch, "synthesize",
        lambda llm, question, results: seen.extend(results) or "final",
    )
    answer = call_router(
        monkeypatch, RouteDecision(route="multistep"), table=table, documents=documents,
    )
    return answer, seen


def test_bridge_step_gets_the_table_value(monkeypatch: Any) -> None:
    """Step 2 runs after step 1 and its question carries step 1's value."""
    asked: list[str] = []
    answer, results = run_plan_route(
        monkeypatch,
        bridge_plan(),
        table=lambda **kwargs: _Table("Computed from the table:\n\nSYN-1", value="SYN-1"),
        documents=lambda c, e, i, body, inc, s, **_: (
            asked.append(body.query) or cited_answer("Health data [1]")
        ),
    )
    assert answer.answer == "final"
    assert asked == ["Category for SYN-1?"]
    assert [result.status for result in results] == ["ok", "ok"]


def test_table_step_gets_earlier_values_as_params(monkeypatch: Any) -> None:
    """A dependent table step receives the earlier value as a variable, not typed text."""
    plan = QueryPlan(
        steps=[
            PlanStep(id=1, question="Top patient?", source="table", table_number=1),
            PlanStep(
                id=2, question="Medications of {patient}?", source="table", table_number=1,
                inputs=[StepInput(name="patient", step=1)],
            ),
        ]
    )
    calls: list[dict[str, Any]] = []

    def table(**kwargs: Any) -> _Table:
        calls.append(kwargs)
        return _Table("Computed from the table:\n\nSYN-1", value="SYN-1")

    run_plan_route(monkeypatch, plan, table=table, documents=None)
    assert calls[1]["params"] == {"patient": "SYN-1"}
    assert calls[1]["question"] == "Medications of $patient?"


def test_not_found_step_blocks_the_next_step(monkeypatch: Any) -> None:
    """When step 1 finds nothing, step 2 never runs and is marked blocked."""
    asked: list[str] = []
    _, results = run_plan_route(
        monkeypatch,
        bridge_plan(),
        table=lambda **kwargs: None,
        documents=lambda c, e, i, body, inc, s, **_: (
            asked.append(body.query) or cited_answer("x")
        ),
    )
    assert asked == []
    assert [result.status for result in results] == ["not_found", "blocked"]


def test_document_step_without_evidence_is_not_found(monkeypatch: Any) -> None:
    """A document step with no cited passages is not_found, not an answer passed along."""
    plan = QueryPlan(steps=[PlanStep(id=1, question="Insurer?", source="documents")])
    _, results = run_plan_route(
        monkeypatch, plan, table=None,
        documents=lambda c, e, i, body, inc, s, **_: document_answer("no evidence"),
    )
    assert [result.status for result in results] == ["not_found"]


def test_multistep_returns_each_document_step_passage_once(monkeypatch: Any) -> None:
    """With include_contexts, retrieved passages of document steps are returned, deduplicated."""
    shared = cited_answer("Found [1]")
    plan = QueryPlan(
        steps=[
            PlanStep(id=1, question="Who?", source="documents"),
            PlanStep(id=2, question="Where?", source="documents"),
        ]
    )
    patch_routes(monkeypatch, "plan_question", lambda *args: plan)
    patch_routes(monkeypatch, "synthesize", lambda llm, question, results: "final")
    documents = shared.model_copy(update={"retrieved_contexts": shared.sources})
    answer = call_router(
        monkeypatch, RouteDecision(route="multistep"),
        documents=lambda c, e, i, body, inc, s, **_: documents, include_contexts=True,
    )
    assert answer.retrieved_contexts == shared.sources


def test_failed_plan_is_a_502_never_a_document_answer(monkeypatch: Any) -> None:
    """If planning fails, /ask reports a 502; the documents are not searched."""

    def broken(*args: Any) -> QueryPlan:
        raise RuntimeError("down")

    patch_routes(monkeypatch, "plan_question", broken)
    with pytest.raises(HTTPException) as caught:
        call_router(monkeypatch, RouteDecision(route="multistep"), documents=_no_documents)
    assert caught.value.status_code == 502
    assert caught.value.detail == multistep_pipeline.PLAN_FAILED


def test_missing_key_fails_with_503_not_documents(monkeypatch: Any) -> None:
    """With no API key the question fails with 503; it is never sent to document search."""
    with pytest.raises(HTTPException) as caught:
        call_router(monkeypatch, RouteDecision(route="sql", dataset_number=1), client=None,
                    documents=_no_documents)
    assert caught.value.status_code == 503
    assert caught.value.detail == question_router.ROUTER_UNAVAILABLE


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (RouterUnavailable("TypeSafeRateLimitError"), 503, question_router.ROUTER_UNAVAILABLE),
        (RouterAnswerInvalid("router_table_unknown"), 502, question_router.ROUTER_INVALID),
    ],
)
def test_router_failure_fails_the_question_not_documents(
    monkeypatch: Any, error: Exception, status: int, detail: str,
) -> None:
    """A router still busy after retries (503) or an unusable answer (502) never searches."""
    def failing(*args: Any, **kwargs: Any) -> RouteDecision:
        """Raise the router failure."""
        raise error

    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: DATASETS)
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "build_decision_client", lambda settings: object())
    patch_routes(monkeypatch, "classify_question", failing)
    patch_routes(monkeypatch, "answer_documents", _no_documents)
    with pytest.raises(HTTPException) as caught:
        question_router.answer_routed(
            None, None, uuid4(), SearchIn(query="Q?"), False, Mock(),  # type: ignore[arg-type]
        )
    assert (caught.value.status_code, caught.value.detail) == (status, detail)


def test_chat_router_failure_streams_an_error_not_documents(monkeypatch: Any) -> None:
    """Chat: a router that stays down becomes an error event, not the document path."""
    def failing(*args: Any, **kwargs: Any) -> RouteDecision:
        """Raise a router that is still busy after its retries."""
        raise RouterUnavailable("TypeSafeAPITimeoutError")

    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: DATASETS)
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "build_decision_client", lambda settings: object())
    patch_routes(monkeypatch, "classify_question", failing)
    routed = question_router.routed_chat_answer(
        None, None, uuid4(), "Q?", Mock(),  # type: ignore[arg-type]
    )
    assert routed is not None
    with pytest.raises(HTTPException) as caught:
        list(routed.deltas)
    assert caught.value.status_code == 503


def test_no_tables_skips_the_decision_model(monkeypatch: Any) -> None:
    """A collection with no tables is answered from the documents without calling the model."""
    calls: list[str] = []
    patch_routes(monkeypatch, "list_datasets", lambda conn, cid: [])
    patch_routes(monkeypatch, "ready_documents", lambda conn, cid: [])
    patch_routes(monkeypatch, "classify_question",
        lambda *args: calls.append("called") or RouteDecision(route="sql"),
    )
    patch_routes(monkeypatch, "answer_documents",
        lambda c, e, i, body, inc, s, **_: document_answer("from documents"),
    )
    question_router.answer_routed(
        db=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        collection_id=uuid4(),
        body=SearchIn(query="Q?"),
        include_contexts=False,
        settings=get_settings(),
    )
    assert calls == []


def test_each_plan_call_uses_its_thinking_level(monkeypatch: Any) -> None:
    """Extraction and the final answer use the synthesis level; table SQL uses the plan level."""
    plan = QueryPlan(
        steps=[
            PlanStep(id=1, question="Top patient?", source="documents", output="patient"),
            PlanStep(
                id=2, question="Medications of {patient}?", source="table", table_number=1,
                inputs=[StepInput(name="patient", step=1)],
            ),
        ]
    )
    patch_routes(monkeypatch, "plan_question", lambda *args: plan)
    monkeypatch.setattr(_PlanLLM, "levels", [])
    call_router(
        monkeypatch, RouteDecision(route="multistep"),
        documents=lambda c, e, i, body, inc, s, **_: cited_answer("SYN-1 [1]"),
    )
    settings = get_settings()
    synthesis, plan_level = settings.plan_synthesis_thinking_level, settings.plan_thinking_level
    assert _PlanLLM.levels == [synthesis, plan_level, synthesis]


def test_table_aliases_use_file_and_sheet_names() -> None:
    """Join names come from the file, plus the sheet when a file has several; never t."""

    def dataset(filename: str, sheet: str) -> DatasetSummary:
        """Return a dataset summary for one file and sheet."""
        return DatasetSummary(table_name="x", sheet_name=sheet, filename=filename, columns=[])

    datasets = [
        dataset("orders.json", "data"), dataset("staff.xlsx", "staff"),
        dataset("staff.xlsx", "stores"), dataset("t.csv", "data"),
    ]
    assert table_aliases(datasets) == ["orders", "staff_staff", "staff_stores", "t_table"]


def test_planner_sees_the_fields_inside_list_columns(monkeypatch) -> None:
    """Column labels get their nested-field notes, matched by the stored column name."""
    datasets = [
        DatasetSummary(
            table_name="d_1", sheet_name="data", filename="orders.json",
            columns=["order_id", "items", "customer.city"],
        )
    ]

    patch_routes(monkeypatch, "nested_column_notes",
        lambda conn, table: {"items": "list of records with fields sku, qty"},
    )
    described = multistep_pipeline._planning_datasets(Mock(), datasets)
    assert described[0].columns == [
        "order_id", "items (list of records with fields sku, qty)", "customer.city",
    ]


def test_joined_table_step_loads_every_table(monkeypatch) -> None:
    """A table step with join_tables answers from all its tables, named for the SQL."""
    datasets = [
        DatasetSummary(table_name="d_1", sheet_name="data", filename="orders.json", columns=[]),
        DatasetSummary(table_name="d_2", sheet_name="data", filename="inventory.csv", columns=[]),
    ]
    seen: dict = {}

    def fake(**kwargs: Any) -> SimpleNamespace:
        """Record the call and return a table result."""
        seen.update(kwargs)
        return SimpleNamespace(answer="Tents", value="Tents")

    patch_routes(monkeypatch, "answer_from_datasets", fake)
    patch_routes(monkeypatch, "build_plan_llm", lambda *args: Mock())
    step = PlanStep(id=1, question="Top category?", source="table", table_number=1, join_tables=[2])
    result = multistep_pipeline._table_step(Mock(), Mock(), uuid4(), step, {}, datasets)
    assert result.status == "ok"
    assert seen["tables"] == [("orders", "d_1"), ("inventory", "d_2")]


def test_ask_passes_the_routers_multihop_flag_to_document_search(monkeypatch: Any) -> None:
    """A hybrid decision with multihop reaches document search with body.multihop set."""
    seen: dict[str, Any] = {}

    def documents(conn, embedder, collection_id, body, include_contexts, settings, split=True):
        seen["multihop"] = body.multihop
        return document_answer("from the documents")

    call_router(monkeypatch, RouteDecision(route="hybrid", multihop=True), documents=documents)
    assert seen == {"multihop": True}


TWO_TABLES = [
    *DATASETS,
    DatasetSummary(
        table_name="d_bbb", sheet_name="Staff", filename="staff.csv", columns=["item", "owner"]
    ),
]


def test_sql_route_joins_the_second_table_in_one_query(monkeypatch: Any) -> None:
    """2026-12-08 (owner): a two-table question is one joined query, never the planner."""
    joined: list[dict] = []

    def fake_joined(**kwargs: Any) -> _Table:
        joined.append(kwargs)
        return _Table("joined answer")

    def no_plan(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a tables-only question must not be planned")

    patch_routes(monkeypatch, "answer_from_datasets", fake_joined)
    patch_routes(monkeypatch, "plan_question", no_plan)
    single = Mock(side_effect=AssertionError("the joined query replaces the one-table query"))
    decision = RouteDecision(route="sql", dataset_number=2, join_dataset_number=1)
    answer = call_router(monkeypatch, decision, datasets=TWO_TABLES, table=single)
    assert (answer.route, answer.answer) == ("sql", "joined answer")
    assert len(joined) == 1
    assert joined[0]["tables"] == [("staff", "d_bbb"), ("sales", "d_aaa")]


def test_sql_route_without_a_join_uses_one_table(monkeypatch: Any) -> None:
    """No join table: the one-table query runs and the joined query is never called."""
    patch_routes(monkeypatch, "answer_from_datasets", Mock(side_effect=AssertionError("no join"))
    )
    decision = RouteDecision(route="sql", dataset_number=1)
    answer = call_router(monkeypatch, decision, datasets=TWO_TABLES)
    assert answer.answer == "12 from the table"
