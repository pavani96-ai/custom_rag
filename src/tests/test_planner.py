"""Tests for the plan checks and the planner call. The model is a fake; no provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import get_settings
from app.exception_handling.exceptions import PlanError
from app.rag.services import multistep_pipeline
from app.schema.models import DocumentSummary, PlanStep, QueryPlan, StepInput


def step(step_id: int, question: str = "Q?", **fields: Any) -> PlanStep:
    """Return a documents step with the given ID and fields."""
    source = fields.pop("source", "documents")
    return PlanStep(id=step_id, question=question, source=source, **fields)


def bridge() -> QueryPlan:
    """A valid two-step plan: a table step, then a documents step that takes its value."""
    return QueryPlan(
        steps=[
            step(1, "Top patient?", source="table", table_number=1),
            step(2, "Category of {patient}?", inputs=[StepInput(name="patient", step=1)]),
        ]
    )


def test_valid_plan_has_no_problems() -> None:
    """A plan whose steps only use earlier steps and known tables passes."""
    assert multistep_pipeline.plan_problems(bridge(), table_count=1, max_steps=4) == []


def test_forward_and_self_dependencies_are_rejected() -> None:
    """A step may not wait for itself or a later step."""
    plan = QueryPlan(steps=[step(1, depends_on=[1]), step(2, depends_on=[3])])
    problems = multistep_pipeline.plan_problems(plan, table_count=0, max_steps=4)
    assert len(problems) == 2


def test_placeholder_without_input_is_rejected() -> None:
    """Every {name} in a question must be an input, and every input must be used."""
    plan = QueryPlan(steps=[step(1), step(2, "Category of {patient}?", depends_on=[1])])
    assert multistep_pipeline.plan_problems(plan, table_count=0, max_steps=4)


def test_unknown_table_is_rejected() -> None:
    """A table step must name one of the collection's tables."""
    plan = QueryPlan(steps=[step(1, source="table", table_number=3)])
    assert multistep_pipeline.plan_problems(plan, table_count=1, max_steps=4)


def test_too_many_steps_are_rejected() -> None:
    """A plan longer than the limit is rejected before anything runs."""
    plan = QueryPlan(steps=[step(number) for number in range(1, 6)])
    assert multistep_pipeline.plan_problems(plan, table_count=0, max_steps=4)


def test_ids_must_run_in_order() -> None:
    """Step IDs must be 1, 2, 3 in plan order."""
    plan = QueryPlan(steps=[step(2), step(1)])
    assert multistep_pipeline.plan_problems(plan, table_count=0, max_steps=4)


class PlanLLM:
    """Returns a fixed plan as JSON from chat and records the prompt and the call options."""

    def __init__(self, plan: QueryPlan | str) -> None:
        self.reply = plan if isinstance(plan, str) else plan.model_dump_json()
        self.prompt = ""
        self.kwargs: dict[str, Any] = {}

    def chat(self, messages: list[Any], **kwargs: Any) -> Any:
        """Record the prompt and options and return the plan JSON."""
        self.prompt = messages[0].content
        self.kwargs = kwargs
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def test_plan_question_returns_a_checked_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The planner formats its prompt and returns a plan that passed the checks."""
    llm = PlanLLM(bridge())
    levels: list[str] = []
    monkeypatch.setattr(
        multistep_pipeline, "build_plan_llm",
        lambda settings, level, model="": levels.append(level) or llm,
    )
    datasets = [
        multistep_pipeline.DatasetSummary(
            table_name="d_a", sheet_name="data", filename="records.json", columns=["id"]
        )
    ]
    plan = multistep_pipeline.plan_question(get_settings(), "Q?", datasets, [])
    assert plan == bridge()
    assert "records.json" in llm.prompt
    assert "Documents steps only look up text" in llm.prompt
    assert "{segment}" in llm.prompt
    assert llm.kwargs["generation_config"]["response_schema"] is QueryPlan
    assert levels == [get_settings().plan_thinking_level]


def test_plan_question_raises_on_a_bad_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan that fails the checks raises PlanError, so the caller falls back."""
    bad = QueryPlan(steps=[step(1, depends_on=[2])])
    monkeypatch.setattr(
        multistep_pipeline, "build_plan_llm", lambda settings, level, model="": PlanLLM(bad)
    )
    with pytest.raises(PlanError):
        multistep_pipeline.plan_question(get_settings(), "Q?", [], [])


def test_table_step_may_join_known_tables() -> None:
    """A table step may join other known tables when one table lacks a needed column."""
    plan = QueryPlan(steps=[step(1, source="table", table_number=1, join_tables=[2])])
    assert multistep_pipeline.plan_problems(plan, table_count=2, max_steps=4) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"source": "table", "table_number": 1, "join_tables": [3]},
        {"source": "table", "table_number": 1, "join_tables": [1]},
        {"source": "documents", "join_tables": [1]},
    ],
)
def test_bad_joins_are_rejected(fields: dict[str, Any]) -> None:
    """Joined tables must exist, differ from the main table, and belong to a table step."""
    plan = QueryPlan(steps=[step(1, **fields)])
    assert multistep_pipeline.plan_problems(plan, table_count=2, max_steps=4)


def test_plan_that_is_not_plan_json_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply that does not match the plan schema raises PlanError."""
    monkeypatch.setattr(
        multistep_pipeline, "build_plan_llm", lambda settings, level, model="": PlanLLM("not json")
    )
    with pytest.raises(PlanError):
        multistep_pipeline.plan_question(get_settings(), "Q?", [], [])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many rows in table 2 have missing values?", "How many rows have missing values?"),
        ("Problems in the data of Table 1 (nulls)?", "Problems in the data (nulls)?"),
        ("Total revenue (from table 3) by region?", "Total revenue by region?"),
        ("Which products sell well in the table?", "Which products sell well in the table?"),
    ],
)
def test_table_number_phrases_are_removed(question: str, expected: str) -> None:
    """The SQL writer sees its table as t, so 'in table 2' would make it answer NOT_FOUND."""
    assert multistep_pipeline.strip_table_numbers(question) == expected


def test_only_table_steps_lose_table_numbers() -> None:
    """Table steps are cleaned; a documents step keeps its words."""
    plan = QueryPlan(
        steps=[
            step(1, "Missing values in table 2?", source="table", table_number=2),
            step(2, "What does table 2 of the report say?"),
        ]
    )
    cleaned = multistep_pipeline.without_table_numbers(plan)
    assert [s.question for s in cleaned.steps] == [
        "Missing values?",
        "What does table 2 of the report say?",
    ]


def test_prompts_send_data_quality_questions_to_the_table() -> None:
    """Rewriter, planner, and SQL writer all treat 'problems in the data' as a table check."""
    from app.rag.prompts.prompts import REWRITE_PROMPT
    from app.rag.structured.table_query import NOT_FOUND_MARKER, SQL_PROMPT

    assert "problems in the data" in REWRITE_PROMPT
    assert "quality of table data" in multistep_pipeline.PLAN_PROMPT
    assert "Never write a table number" in multistep_pipeline.PLAN_PROMPT
    rule = f"quality of the data is always answerable from the table, never {NOT_FOUND_MARKER}"
    assert rule in SQL_PROMPT


def test_table_files_are_not_listed_as_documents() -> None:
    """A table file has no chunks, so the planner sees it only among the tables."""
    documents = [
        DocumentSummary(document_id="1", filename="annual_statements.csv"),
        DocumentSummary(document_id="2", filename="Sales.XLSX"),
        DocumentSummary(document_id="3", filename="policy.pdf"),
    ]
    assert multistep_pipeline._document_lines(documents) == "- policy.pdf"
    assert multistep_pipeline._document_lines(documents[:2]) == "(none)"


def test_plan_prompt_says_a_table_file_is_never_a_document() -> None:
    """A table file is a table step, never a document; no table overview recipe is given."""
    assert "never a document" in multistep_pipeline.PLAN_PROMPT
    assert "row count" not in multistep_pipeline.PLAN_PROMPT
