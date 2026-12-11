"""Plan-and-execute as a LangGraph graph: plan, run the steps in dependency waves, synthesize.

The nodes only order the work. The planner, the step runners (table SQL, document search), and
the answer writer come from `rag/services/multistep_pipeline.py` through `PlanRun`, the graph's
runtime context, so the graph never holds a database connection or a model in its state.

The nodes are async and run on the caller's event loop, with no threads. Steps of one wave run at
the same time (one `Send` per step, capped by `max_concurrency` in the run config). A step whose
dependency did not succeed is blocked and never runs. Each node reports through the stream writer
as soon as it knows something, so a caller streaming with `stream_mode="custom"` sees:
`{"planned": n}`, then `{"result": StepResult}` per step in the order they finish, then
`{"stage": "writing"}` and `{"answer": piece}` for each piece of the final answer.
"""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from app.observability.logs import get_logger
from app.observability.tracing import record_step, timed_stage
from app.schema.models import CitedPassage, PlanStep, QueryPlan, StepStatus

logger = get_logger(__name__)


@dataclass(frozen=True)
class StepResult:
    """The outcome of one step: its status, the answer text, and the value later steps use.

    contexts holds the passages a document step retrieved (empty for table steps).
    """

    step: PlanStep
    status: StepStatus
    text: str = ""
    value: Any = None
    contexts: tuple[CitedPassage, ...] = ()


StepRunner = Callable[[PlanStep, dict[str, Any]], Awaitable[StepResult]]


async def _no_plan() -> QueryPlan:
    """Fail loudly: the execution-only graph is given its plan and never plans."""
    raise RuntimeError("this graph runs a given plan; it has no planner")


async def _no_answer(results: list[StepResult]) -> AsyncIterator[str]:
    """Fail loudly: the execution-only graph stops after the steps and writes no answer."""
    raise RuntimeError("this graph runs the steps only; it writes no answer")
    yield ""  # pragma: no cover  (makes this an async generator)


@dataclass(frozen=True)
class PlanRun:
    """What the nodes call. Passed as the runtime context, never stored in graph state.

    make_plan returns a checked plan or raises; runner_for returns the step runner for a plan;
    write_answer turns the results (in plan order) into the answer's pieces.
    """

    runner_for: Callable[[QueryPlan], StepRunner]
    make_plan: Callable[[], Awaitable[QueryPlan]] = _no_plan
    write_answer: Callable[[list[StepResult]], AsyncIterator[str]] = _no_answer


def merge_results(
    known: dict[int, StepResult], new: dict[int, StepResult]
) -> dict[int, StepResult]:
    """Add the results of steps that just finished (parallel steps write at the same time)."""
    return {**known, **new}


class PlanState(TypedDict, total=False):
    """State of one multistep question as it moves through the graph."""

    plan: QueryPlan
    results: Annotated[dict[int, StepResult], merge_results]  # by step ID
    wave: list[int]  # IDs of the steps the next `run_step` round runs
    answer: str


class StepTask(TypedDict):
    """Input of one `run_step` call: its step, the plan, and the results known when it started."""

    plan: QueryPlan
    step: PlanStep
    results: dict[int, StepResult]


def dependencies(step: PlanStep) -> set[int]:
    """Return the IDs of the steps this step waits for: depends_on plus its inputs."""
    return set(step.depends_on) | {item.step for item in step.inputs}


async def run_one_step(
    step: PlanStep, run_step: StepRunner, results: dict[int, StepResult]
) -> StepResult:
    """Run one step with its input values. An error marks the step failed."""
    inputs = {item.name: results[item.step].value for item in step.inputs}
    started = time.perf_counter()
    with timed_stage("plan_step"):
        record_step(input=step.question, metadata={"step": step.id, "source": step.source})
        try:
            result = await run_step(step, inputs)
        except Exception:
            logger.exception("plan_step_error", step=step.id)
            result = StepResult(step=step, status="failed")
        record_step(output={"status": result.status, "text": result.text})
    logger.info(
        "plan_step", step=result.step.id, source=result.step.source,
        depends_on=sorted(dependencies(result.step)), status=result.status,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return result


def in_plan_order(plan: QueryPlan, results: dict[int, StepResult]) -> list[StepResult]:
    """Return the results in the order of the plan's steps."""
    return [results[step.id] for step in plan.steps]


async def plan_node(state: PlanState, runtime: Runtime[PlanRun]) -> dict[str, Any]:
    """Ask for the checked plan; a failed plan raises out of the graph."""
    plan = await runtime.context.make_plan()
    get_stream_writer()({"planned": len(plan.steps)})
    return {"plan": plan}


async def schedule_node(state: PlanState) -> dict[str, Any]:
    """Pick the next wave: steps whose dependencies are known. Block those that cannot run.

    A wave step whose dependency did not succeed is blocked. When no pending step has all its
    dependencies known, every pending step is blocked (they can never run).
    """
    results = state.get("results", {})
    pending = [step for step in state["plan"].steps if step.id not in results]
    wave = [step for step in pending if dependencies(step) <= results.keys()]
    if not wave:
        return {"results": _blocked(pending, log=False), "wave": []}
    runnable = [step for step in wave if _dependencies_ok(step, results)]
    blocked = [step for step in wave if step not in runnable]
    return {"results": _blocked(blocked, log=True), "wave": [step.id for step in runnable]}


def _dependencies_ok(step: PlanStep, results: dict[int, StepResult]) -> bool:
    """True when every step this step waits for succeeded."""
    return all(results[other].status == "ok" for other in dependencies(step))


def _blocked(steps: list[PlanStep], log: bool) -> dict[int, StepResult]:
    """Mark the steps blocked and report each one."""
    writer = get_stream_writer()
    blocked = {}
    for step in steps:
        result = StepResult(step=step, status="blocked")
        if log:
            logger.info(
                "plan_step", step=result.step.id, source=result.step.source,
                depends_on=sorted(dependencies(result.step)), status=result.status,
                duration_ms=0.0,
            )
        writer({"result": result})
        blocked[step.id] = result
    return blocked


async def run_step_node(task: StepTask, runtime: Runtime[PlanRun]) -> dict[str, Any]:
    """Run one step and report its result as soon as it is known."""
    runner = runtime.context.runner_for(task["plan"])
    result = await run_one_step(task["step"], runner, task["results"])
    get_stream_writer()({"result": result})
    return {"results": {result.step.id: result}}


async def synthesize_node(state: PlanState, runtime: Runtime[PlanRun]) -> dict[str, Any]:
    """Write the answer from the results in plan order, reporting each piece."""
    writer = get_stream_writer()
    writer({"stage": "writing"})
    pieces = []
    results = in_plan_order(state["plan"], state["results"])
    async for piece in runtime.context.write_answer(results):
        writer({"answer": piece})
        pieces.append(piece)
    return {"answer": "".join(pieces)}


def _next_after_schedule(done: str) -> Callable[[PlanState], list[Send] | str]:
    """Return the edge after `schedule`: run the wave, schedule again, or finish at done."""

    def route(state: PlanState) -> list[Send] | str:
        """Send each wave step to run_step; loop while steps are pending; else finish."""
        plan, results = state["plan"], state.get("results", {})
        if state.get("wave"):
            return [_task(plan, step_id, results) for step_id in state["wave"]]
        if len(results) < len(plan.steps):
            return "schedule"
        return done

    return route


def _task(plan: QueryPlan, step_id: int, results: dict[int, StepResult]) -> Send:
    """Return the Send that runs one step with a snapshot of the results so far."""
    step = next(item for item in plan.steps if item.id == step_id)
    return Send("run_step", StepTask(plan=plan, step=step, results=dict(results)))


def _add_steps(builder: StateGraph, done: str) -> None:
    """Add the schedule ⇄ run_step loop, which ends at done once every step has a result."""
    builder.add_node("schedule", schedule_node)
    builder.add_node("run_step", run_step_node)
    builder.add_conditional_edges(
        "schedule", _next_after_schedule(done), ["run_step", "schedule", done]
    )
    builder.add_edge("run_step", "schedule")


def build_execution_graph() -> CompiledStateGraph:
    """Compile the graph that runs a given plan's steps (input: plan and empty results)."""
    builder = StateGraph(PlanState, context_schema=PlanRun)
    _add_steps(builder, done=END)
    builder.add_edge(START, "schedule")
    return builder.compile()


def build_multistep_graph() -> CompiledStateGraph:
    """Compile plan → steps → synthesize (input: empty results)."""
    builder = StateGraph(PlanState, context_schema=PlanRun)
    builder.add_node("plan", plan_node)
    builder.add_node("synthesize", synthesize_node)
    _add_steps(builder, done="synthesize")
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "schedule")
    builder.add_edge("synthesize", END)
    return builder.compile()


EXECUTION_GRAPH = build_execution_graph()
MULTISTEP_GRAPH = build_multistep_graph()


async def plan_events(
    graph: CompiledStateGraph, state: PlanState, run: PlanRun, max_parallel: int
) -> AsyncIterator[dict[str, Any]]:
    """Run the graph and yield each event its nodes report, as soon as it is reported.

    max_parallel caps how many steps run at the same time (PLAN_MAX_PARALLEL_STEPS).
    """
    config = {"max_concurrency": max(1, max_parallel)}
    async for event in graph.astream(state, config=config, context=run, stream_mode="custom"):
        yield event


async def run_graph(
    graph: CompiledStateGraph, state: PlanState, run: PlanRun, max_parallel: int
) -> PlanState:
    """Run the graph to its end and return the final state (nothing is streamed)."""
    config = {"max_concurrency": max(1, max_parallel)}
    return await graph.ainvoke(state, config=config, context=run)
