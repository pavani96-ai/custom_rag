"""Tests for running a plan: waves, blocking, and the final answer. No provider calls."""

import threading
from typing import Any

from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE
from app.rag.services import multistep_pipeline
from app.rag.services.multistep_pipeline import StepResult
from app.schema.models import PlanStep, QueryPlan, StepInput

MAX_PARALLEL = 4


def step(step_id: int, question: str = "Q?", **fields: Any) -> PlanStep:
    """Return a documents step with the given ID and fields."""
    return PlanStep(id=step_id, question=question, source="documents", **fields)


def test_independent_steps_run_at_the_same_time() -> None:
    """Two steps with no dependencies must both be running to pass the barrier."""
    barrier = threading.Barrier(2, timeout=5)

    def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        barrier.wait()
        return StepResult(step=item, status="ok", text="a", value="a")

    results = multistep_pipeline.run_plan(QueryPlan(steps=[step(1), step(2)]), run, MAX_PARALLEL)
    assert [result.status for result in results] == ["ok", "ok"]


def test_dependent_step_gets_the_earlier_value() -> None:
    """A step runs after its dependency and receives that step's value by input name."""
    seen: list[dict[str, Any]] = []
    plan = QueryPlan(
        steps=[step(1), step(2, "About {name}?", inputs=[StepInput(name="name", step=1)])]
    )

    def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        seen.append(inputs)
        return StepResult(step=item, status="ok", text="t", value=f"value {item.id}")

    multistep_pipeline.run_plan(plan, run, MAX_PARALLEL)
    assert seen == [{}, {"name": "value 1"}]


def test_failed_dependency_blocks_the_step() -> None:
    """A step whose dependency failed is blocked and never runs, nor does anything after it."""
    ran: list[int] = []
    plan = QueryPlan(steps=[step(1), step(2, depends_on=[1]), step(3, depends_on=[2])])

    def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        ran.append(item.id)
        raise RuntimeError("search down")

    results = multistep_pipeline.run_plan(plan, run, MAX_PARALLEL)
    assert ran == [1]
    assert [result.status for result in results] == ["failed", "blocked", "blocked"]


def test_iter_plan_yields_each_result_as_its_step_finishes() -> None:
    """A fast step is reported before a slow one in the same wave; blocked steps come too."""
    slow_may_finish = threading.Event()
    plan = QueryPlan(steps=[step(1), step(2), step(3, depends_on=[2])])

    def run(item: PlanStep, inputs: dict[str, Any]) -> StepResult:
        if item.id == 1:
            assert slow_may_finish.wait(timeout=5)
            return StepResult(step=item, status="ok")
        return StepResult(step=item, status="not_found")

    order: list[tuple[int, str]] = []
    for result in multistep_pipeline.iter_plan(plan, run, MAX_PARALLEL):
        order.append((result.step.id, result.status))
        slow_may_finish.set()
    assert order == [(2, "not_found"), (1, "ok"), (3, "blocked")]


def test_fill_question_replaces_known_placeholders() -> None:
    """Placeholders with a value are replaced, and unknown ones are left as they are."""
    assert multistep_pipeline.fill_question("A {x} and {y}", {"x": "1"}) == "A 1 and {y}"


def test_used_as_input_lists_steps_that_feed_others() -> None:
    """Only steps whose value a later step takes are listed."""
    plan = QueryPlan(steps=[step(1), step(2), step(3, "{a}", inputs=[StepInput(name="a", step=2)])])
    assert multistep_pipeline.used_as_input(plan) == {2}


class CompleteLLM:
    """Records the prompt and returns fixed text."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> Any:
        """Record the prompt and return an object with a text attribute."""
        self.prompts.append(prompt)
        return type("Reply", (), {"text": "final answer"})()


def test_synthesis_sees_each_step_status() -> None:
    """The final prompt lists every step with its status, and hides answers that are not ok."""
    llm = CompleteLLM()
    results = [
        StepResult(step=step(1, "Who?"), status="ok", text="Imran Rao"),
        StepResult(step=step(2, "Insurer?"), status="not_found", text="Acme Insurance"),
    ]
    assert multistep_pipeline.synthesize(llm, "Q?", results) == "final answer"  # type: ignore[arg-type]
    assert "[ok] Who?" in llm.prompts[0]
    assert "[not_found] Insurer?" in llm.prompts[0]
    assert "Acme Insurance" not in llm.prompts[0]


def test_synthesis_without_any_ok_step_makes_no_call() -> None:
    """When no step has a usable answer, the answer is the no-evidence text."""
    llm = CompleteLLM()
    results = [StepResult(step=step(1), status="blocked")]
    assert multistep_pipeline.synthesize(llm, "Q?", results) == INSUFFICIENT_EVIDENCE  # type: ignore[arg-type]
    assert llm.prompts == []


def test_one_step_plan_returns_its_answer_without_a_call() -> None:
    """A single ok step is already the answer, so no final model call is made."""
    llm = CompleteLLM()
    results = [StepResult(step=step(1), status="ok", text="Agentforce Contact Center")]
    answer = multistep_pipeline.synthesize(llm, "Q?", results)  # type: ignore[arg-type]
    assert answer == "Agentforce Contact Center"
    assert llm.prompts == []


class StreamLLM:
    """Streams fixed pieces and records each prompt when the stream is read."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def stream_complete(self, prompt: str) -> Any:
        """Record the prompt and yield objects with a delta attribute."""
        self.prompts.append(prompt)
        for piece in ["Imran ", "Rao", ""]:
            yield type("Chunk", (), {"delta": piece})()


def test_synthesize_stream_yields_the_final_answer_in_pieces() -> None:
    """The final answer streams piece by piece, and the call starts only when it is read."""
    llm = StreamLLM()
    results = [
        StepResult(step=step(1, "Who?"), status="ok", text="Imran Rao"),
        StepResult(step=step(2, "Insurer?"), status="not_found"),
    ]
    stream = multistep_pipeline.synthesize_stream(llm, "Q?", results)  # type: ignore[arg-type]
    assert llm.prompts == []
    assert list(stream) == ["Imran ", "Rao"]
    assert "[not_found] Insurer?" in llm.prompts[0]


def test_synthesize_stream_without_ok_steps_makes_no_call() -> None:
    """No usable step streams the no-evidence text, and a one-step plan its own answer."""
    llm = StreamLLM()
    blocked = [StepResult(step=step(1), status="blocked")]
    single = [StepResult(step=step(1), status="ok", text="61")]
    stream: Any = multistep_pipeline.synthesize_stream
    assert list(stream(llm, "Q?", blocked)) == [INSUFFICIENT_EVIDENCE]
    assert list(stream(llm, "Q?", single)) == ["61"]
    assert llm.prompts == []


def test_value_text_writes_records_as_fields() -> None:
    """A record becomes `field: value` pairs and a list is joined with commas."""
    record = {"store_id": "S05", "store_name": "Northgate"}
    assert multistep_pipeline.value_text(record) == "store_id: S05; store_name: Northgate"
    assert multistep_pipeline.value_text(["HL-1003", "HL-1004"]) == "HL-1003, HL-1004"
    assert multistep_pipeline.value_text(12) == "12"


def test_max_parallel_caps_the_steps_running_at_once() -> None:
    """With max_parallel 1, independent steps run one at a time (PLAN_MAX_PARALLEL_STEPS)."""
    running, peak = 0, 0
    lock = threading.Lock()

    def run(plan_step: PlanStep, inputs: dict[str, Any]) -> StepResult:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        with lock:
            running -= 1
        return StepResult(step=plan_step, status="ok", text="x", value="x")

    multistep_pipeline.run_plan(QueryPlan(steps=[step(1), step(2), step(3)]), run, 1)
    assert peak == 1
