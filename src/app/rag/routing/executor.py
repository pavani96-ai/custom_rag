"""Run a checked plan: steps run in waves, and each step's result is checked before it is used.

Steps whose dependencies are done run at the same time. A step whose dependency did not
return a usable answer is blocked and never runs, so a failure is never passed along as an
answer. The final answer is written from the step results and their statuses.
"""

import contextvars
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Literal

from llama_index.core.llms import LLM

from app.guardrails.untrusted import QUESTION_RULE, user_question
from app.observability import get_logger
from app.observability.langfuse_tracing import record_step
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE
from app.rag.routing.planner import PLACEHOLDER, dependencies
from app.schema.models import CitedPassage, PlanStep, QueryPlan

logger = get_logger(__name__)

StepStatus = Literal["ok", "not_found", "failed", "blocked"]
MAX_PARALLEL_STEPS = 4
SYNTHESIS_PROMPT = (
    "Answer the user question using only the step results below. Use only results whose "
    "status is ok. For any step whose status is not_found, failed, or blocked, say plainly "
    "which part could not be answered from the data, and never guess it. When a result lists "
    "several matching records, mention only those that answer the question. Do not include "
    f"bracketed citation numbers. {QUESTION_RULE}"
    "\n\nUser question: {question}\n\nStep results:\n{results}\n\nAnswer:"
)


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


StepRunner = Callable[[PlanStep, dict[str, Any]], StepResult]


def run_plan(plan: QueryPlan, run_step: StepRunner) -> list[StepResult]:
    """Run every step once in dependency order and return the results in plan order."""
    results = {result.step.id: result for result in iter_plan(plan, run_step)}
    return [results[step.id] for step in plan.steps]


def iter_plan(plan: QueryPlan, run_step: StepRunner) -> Iterator[StepResult]:
    """Run every step once in dependency order, yielding each result as soon as it is known.

    Steps of one wave run at the same time; their results arrive in the order they finish.
    Steps that can never run (their dependencies failed or never ran) are yielded as blocked.
    """
    results: dict[int, StepResult] = {}
    pending = list(plan.steps)
    while pending:
        wave = [step for step in pending if dependencies(step) <= results.keys()]
        if not wave:
            break
        pending = [step for step in pending if step not in wave]
        for result in _run_wave(wave, run_step, results):
            results[result.step.id] = result
            yield result
    for step in pending:
        yield StepResult(step=step, status="blocked")


def used_as_input(plan: QueryPlan) -> set[int]:
    """Return the IDs of steps whose value a later step takes as an input."""
    return {item.step for step in plan.steps for item in step.inputs}


def fill_question(question: str, values: dict[str, str]) -> str:
    """Replace each {name} placeholder with its text."""
    return PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), question)


def value_text(value: Any) -> str:
    """Write a step value as plain text for a document question: fields as `name: value`."""
    if isinstance(value, dict):
        return "; ".join(f"{key}: {value_text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(value_text(item) for item in value)
    return str(value)


def synthesize_stream(llm: LLM, question: str, results: list[StepResult]) -> Iterator[str]:
    """Stream the final answer from the step results, with the same rules as synthesize.

    No usable result or a one-step plan yields one piece of text with no model call.
    """
    usable = [result for result in results if result.status == "ok"]
    if not usable:
        return iter([INSUFFICIENT_EVIDENCE])
    if len(results) == 1:
        return iter([usable[0].text])
    prompt = SYNTHESIS_PROMPT.format(
        question=user_question(question), results=_results_text(results)
    )
    return _stream_deltas(llm, prompt)


def _stream_deltas(llm: LLM, prompt: str) -> Iterator[str]:
    """Yield the model's text as it arrives. The call starts at the first read."""
    with llm_stage("plan_synthesis"):
        stream = llm.stream_complete(prompt)
    for chunk in stream:
        if chunk.delta:
            yield chunk.delta


def synthesize(llm: LLM, question: str, results: list[StepResult]) -> str:
    """Write the final answer from the step results. No usable result means no evidence.

    A one-step plan returns that step's answer as-is, with no model call.
    """
    usable = [result for result in results if result.status == "ok"]
    if not usable:
        return INSUFFICIENT_EVIDENCE
    if len(results) == 1:
        return usable[0].text
    prompt = SYNTHESIS_PROMPT.format(
        question=user_question(question), results=_results_text(results)
    )
    with timed_stage("plan_synthesis"), llm_stage("plan_synthesis"):
        return str(llm.complete(prompt).text).strip()


def _run_wave(
    wave: list[PlanStep], run_step: StepRunner, results: dict[int, StepResult]
) -> Iterator[StepResult]:
    """Block steps whose dependencies failed, run the rest at the same time, yield each result."""
    runnable = []
    for step in wave:
        if all(results[other].status == "ok" for other in dependencies(step)):
            runnable.append(step)
        else:
            blocked = StepResult(step=step, status="blocked")
            _log_step(blocked, 0.0)
            yield blocked
    if not runnable:
        return
    workers = max(1, min(MAX_PARALLEL_STEPS, len(runnable)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _run_step, step, run_step, results)
            for step in runnable
        ]
        for future in as_completed(futures):
            yield future.result()


def _run_step(step: PlanStep, run_step: StepRunner, results: dict[int, StepResult]) -> StepResult:
    """Run one step with its input values. An error marks the step failed."""
    inputs = {item.name: results[item.step].value for item in step.inputs}
    started = time.perf_counter()
    with timed_stage("plan_step"):
        record_step(input=step.question, metadata={"step": step.id, "source": step.source})
        try:
            result = run_step(step, inputs)
        except Exception:
            logger.exception("plan_step_error", step=step.id)
            result = StepResult(step=step, status="failed")
        record_step(output={"status": result.status, "text": result.text})
    _log_step(result, time.perf_counter() - started)
    return result


def _log_step(result: StepResult, seconds: float) -> None:
    """Log one step's source, dependencies, status, and duration."""
    logger.info(
        "plan_step",
        step=result.step.id,
        source=result.step.source,
        depends_on=sorted(dependencies(result.step)),
        status=result.status,
        duration_ms=round(seconds * 1000, 2),
    )


def _results_text(results: list[StepResult]) -> str:
    """List each step's question, status, and answer for the synthesis prompt."""
    lines = []
    for result in results:
        answer = result.text if result.status == "ok" else "(no answer)"
        lines.append(f"{result.step.id}. [{result.status}] {result.step.question}\n   {answer}")
    return "\n".join(lines)
