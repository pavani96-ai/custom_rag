"""Tests for running a plan: waves, blocking, and the final answer. No provider calls."""

import asyncio
from typing import Any

import pytest

from app.rag.orchestration.multistep_graph import StepResult
from app.rag.services import multistep_pipeline
from app.schema.models import PlanStep, QueryPlan, StepInput

pytestmark = pytest.mark.anyio

MAX_PARALLEL = 4


def step(step_id: int, question: str = "Q?", **fields: Any) -> PlanStep:
    """Return a documents step with the given ID and fields."""
    return PlanStep(id=step_id, question=question, source="documents", **fields)


async def test_independent_steps_run_at_the_same_time() -> None:
    """Two steps with no dependencies must both be running to pass the barrier."""
    barrier = asyncio.Barrier(2)

    async def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return StepResult(step=item, status="ok", text="a", value="a")

    results = await multistep_pipeline.run_plan(
        QueryPlan(steps=[step(1), step(2)]), run, MAX_PARALLEL
    )
    assert [result.status for result in results] == ["ok", "ok"]


async def test_dependent_step_gets_the_earlier_value() -> None:
    """A step runs after its dependency and receives that step's value by input name."""
    seen: list[dict[str, Any]] = []
    plan = QueryPlan(
        steps=[step(1), step(2, "About {name}?", inputs=[StepInput(name="name", step=1)])]
    )

    async def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        seen.append(inputs)
        return StepResult(step=item, status="ok", text="t", value=f"value {item.id}")

    await multistep_pipeline.run_plan(plan, run, MAX_PARALLEL)
    assert seen == [{}, {"name": "value 1"}]


async def test_failed_dependency_blocks_the_step() -> None:
    """A step whose dependency failed is blocked and never runs, nor does anything after it."""
    ran: list[int] = []
    plan = QueryPlan(steps=[step(1), step(2, depends_on=[1]), step(3, depends_on=[2])])

    async def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        ran.append(item.id)
        raise RuntimeError("search down")

    results = await multistep_pipeline.run_plan(plan, run, MAX_PARALLEL)
    assert ran == [1]
    assert [result.status for result in results] == ["failed", "blocked", "blocked"]


class StreamLLM:
    """Streams fixed pieces and records each prompt when the stream is read."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def astream_complete(self, prompt: str) -> Any:
        """Record the prompt and return a stream of objects with a delta attribute."""
        self.prompts.append(prompt)

        async def pieces() -> Any:
            for piece in ["Imran ", "Rao", ""]:
                yield type("Chunk", (), {"delta": piece})()

        return pieces()


async def test_synthesize_stream_yields_the_final_answer_in_pieces() -> None:
    """The final answer streams piece by piece, and the call starts only when it is read."""
    llm = StreamLLM()
    results = [
        StepResult(step=step(1, "Who?"), status="ok", text="Imran Rao"),
        StepResult(step=step(2, "Insurer?"), status="not_found"),
    ]
    stream = multistep_pipeline.synthesize_stream(llm, "Q?", results)  # type: ignore[arg-type]
    assert llm.prompts == []
    assert [piece async for piece in stream] == ["Imran ", "Rao"]
    assert "[not_found] Insurer?" in llm.prompts[0]


MAX_PARALLEL_CAPS_THE_STEPS_RUNNING_AT_ONCE_CASES = [1, 2]


async def test_max_parallel_caps_the_steps_running_at_once() -> None:
    """With PLAN_MAX_PARALLEL_STEPS=cap, no more than cap steps run at once, and none hangs."""
    for cap in MAX_PARALLEL_CAPS_THE_STEPS_RUNNING_AT_ONCE_CASES:
        running, peak = 0, 0

        async def run(plan_step: PlanStep, inputs: dict[str, Any]) -> StepResult:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return StepResult(step=plan_step, status="ok", text="x", value="x")

        plan = QueryPlan(steps=[step(1), step(2), step(3)])
        await asyncio.wait_for(multistep_pipeline.run_plan(plan, run, cap), timeout=10)
        assert peak == cap
