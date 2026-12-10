"""Tests for the plan checks and the planner call. The model is a fake; no provider calls."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import get_settings
from app.exception_handling.exceptions import PlanError
from app.rag.services import multistep_pipeline
from app.schema.models import PlanStep, QueryPlan, StepInput

pytestmark = pytest.mark.anyio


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


class PlanLLM:
    """Returns a fixed plan as JSON from chat and records the prompt and the call options."""

    def __init__(self, plan: QueryPlan | str) -> None:
        self.reply = plan if isinstance(plan, str) else plan.model_dump_json()
        self.prompt = ""
        self.kwargs: dict[str, Any] = {}

    async def achat(self, messages: list[Any], **kwargs: Any) -> Any:
        """Record the prompt and options and return the plan JSON."""
        self.prompt = messages[0].content
        self.kwargs = kwargs
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


async def test_plan_question_returns_a_checked_plan(monkeypatch: pytest.MonkeyPatch) -> None:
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
    plan = await multistep_pipeline.plan_question(get_settings(), "Q?", datasets, [])
    assert plan == bridge()
    assert "records.json" in llm.prompt
    assert "Documents steps only look up text" in llm.prompt
    assert "{segment}" in llm.prompt
    assert llm.kwargs["generation_config"]["response_schema"] is QueryPlan
    assert levels == [get_settings().plan_thinking_level]


async def test_plan_question_raises_on_a_bad_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan that fails the checks raises PlanError, so the caller falls back."""
    bad = QueryPlan(steps=[step(1, depends_on=[2])])
    monkeypatch.setattr(
        multistep_pipeline, "build_plan_llm", lambda settings, level, model="": PlanLLM(bad)
    )
    with pytest.raises(PlanError):
        await multistep_pipeline.plan_question(get_settings(), "Q?", [], [])
