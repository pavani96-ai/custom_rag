"""Tests for the question router. The model is a fake; no provider call is made."""

from types import SimpleNamespace
from typing import Any

from app.rag.routing.classifier import (
    FALLBACK_REASON,
    classify_question,
    table_for,
)
from app.schema.models import DatasetSummary, RouteDecision, SubQuestion

DATASETS = [
    DatasetSummary(
        table_name="d_aaa", sheet_name="Jan", filename="sales.xlsx", columns=["item", "revenue"]
    ),
    DatasetSummary(
        table_name="d_bbb", sheet_name="data", filename="feedback.csv", columns=["product"]
    ),
]


class FakeStructuredLLM:
    """Returns a fixed parsed object from complete(), or raises when given an exception."""

    def __init__(self, raw: Any = None, error: Exception | None = None) -> None:
        self.raw = raw
        self.error = error
        self.prompts: list[str] = []

    def as_structured_llm(self, output_cls: type) -> "FakeStructuredLLM":
        """Return self, asserting the router asks for a RouteDecision."""
        assert output_cls is RouteDecision
        return self

    def complete(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the scripted object, or raise the scripted error."""
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(raw=self.raw)


def test_documents_route_is_returned_as_is() -> None:
    """A documents answer needs no dataset and passes through unchanged."""
    llm = FakeStructuredLLM(RouteDecision(route="documents", reason="policy text"))
    decision = classify_question(llm, "What is the leave policy?", DATASETS)
    assert decision.route == "documents"
    assert table_for(decision, DATASETS) is None


def test_table_route_maps_number_to_internal_table_name() -> None:
    """The model answers with a dataset number, and the router maps it to the table name."""
    llm = FakeStructuredLLM(RouteDecision(route="table", dataset_number=1, reason="sums revenue"))
    decision = classify_question(llm, "Total revenue?", DATASETS)
    assert decision.route == "table"
    assert table_for(decision, DATASETS) == "d_aaa"


def test_prompt_lists_datasets_without_internal_ids() -> None:
    """Table names are operational IDs, so the prompt shows numbers, files, and columns only."""
    llm = FakeStructuredLLM(RouteDecision(route="documents"))
    classify_question(llm, "Q?", DATASETS)
    prompt = llm.prompts[0]
    assert "1. file: sales.xlsx, sheet: Jan, columns: item, revenue" in prompt
    assert "d_aaa" not in prompt and "d_bbb" not in prompt


def test_model_error_falls_back_to_documents() -> None:
    """A failed model call never fails the turn; it routes to documents."""
    llm = FakeStructuredLLM(error=RuntimeError("provider down"))
    decision = classify_question(llm, "Total?", DATASETS)
    assert decision.route == "documents"
    assert decision.reason == FALLBACK_REASON


def test_unexpected_answer_type_falls_back_to_documents() -> None:
    """A reply that is not a RouteDecision is treated as no answer."""
    llm = FakeStructuredLLM(raw="table please")
    assert classify_question(llm, "Total?", DATASETS).route == "documents"


def test_table_route_with_unknown_number_falls_back_to_documents() -> None:
    """A table answer that points at no dataset is not trusted."""
    llm = FakeStructuredLLM(RouteDecision(route="table", dataset_number=9))
    decision = classify_question(llm, "Total?", DATASETS)
    assert decision.route == "documents"
    assert table_for(decision, DATASETS) is None


def part(text: str, source: str = "documents", number: int | None = None) -> SubQuestion:
    """Build one sub-question for a router answer."""
    return SubQuestion(text=text, source=source, dataset_number=number)  # type: ignore[arg-type]


def test_parallel_route_keeps_ordered_parts_with_their_tables() -> None:
    """Independent parts keep their order, and table parts resolve to their table names."""
    raw = RouteDecision(
        route="parallel",
        sub_questions=[part("total revenue", "table", 1), part("leave policy")],
    )
    decision = classify_question(FakeStructuredLLM(raw), "Revenue and policy?", DATASETS)
    assert decision.route == "parallel"
    assert [p.text for p in decision.sub_questions] == ["total revenue", "leave policy"]
    assert decision.sub_questions[0].dataset_number == 1


def test_multistep_route_keeps_part_order() -> None:
    """Dependent parts keep the order the router gave them."""
    raw = RouteDecision(
        route="multistep",
        sub_questions=[part("which product sold most", "table", 1), part("what does the note say")],
    )
    decision = classify_question(FakeStructuredLLM(raw), "Q?", DATASETS)
    assert decision.route == "multistep"
    assert [p.text for p in decision.sub_questions][0] == "which product sold most"


def test_table_part_with_unknown_number_becomes_a_document_part() -> None:
    """A table part that names no dataset is answered from documents instead."""
    raw = RouteDecision(
        route="parallel",
        sub_questions=[part("total", "table", 9), part("policy")],
    )
    decision = classify_question(FakeStructuredLLM(raw), "Q?", DATASETS)
    assert decision.sub_questions[0].source == "documents"


def test_single_table_part_collapses_to_table_route() -> None:
    """A composed answer with one usable table part is just a table question."""
    raw = RouteDecision(route="multistep", sub_questions=[part("total", "table", 1)])
    decision = classify_question(FakeStructuredLLM(raw), "Total?", DATASETS)
    assert decision.route == "table"
    assert table_for(decision, DATASETS) == "d_aaa"


def test_single_document_part_collapses_to_documents_route() -> None:
    """A composed answer with one document part is just a document question."""
    raw = RouteDecision(route="parallel", sub_questions=[part("policy")])
    assert classify_question(FakeStructuredLLM(raw), "Q?", DATASETS).route == "documents"


def test_composed_route_with_no_parts_falls_back_to_documents() -> None:
    """A parallel answer with no sub-questions is not trusted."""
    raw = RouteDecision(route="parallel", sub_questions=[part("   ")])
    decision = classify_question(FakeStructuredLLM(raw), "Q?", DATASETS)
    assert decision.route == "documents"
    assert decision.reason == FALLBACK_REASON


def test_composed_route_keeps_at_most_four_parts() -> None:
    """More than four parts is cut to four, so one question cannot fan out without limit."""
    raw = RouteDecision(route="parallel", sub_questions=[part(f"part {i}") for i in range(6)])
    decision = classify_question(FakeStructuredLLM(raw), "Q?", DATASETS)
    assert len(decision.sub_questions) == 4


def test_no_tables_skips_the_model() -> None:
    """With no datasets in the collection, the model is not called at all."""
    llm = FakeStructuredLLM(RouteDecision(route="table", dataset_number=1))
    decision = classify_question(llm, "Total?", [])
    assert decision.route == "documents"
    assert llm.prompts == []
