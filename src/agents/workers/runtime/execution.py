"""Running a skill: the budget check, the span, and the service boundary.

`run_skill` checks the caller's budget and runs the handler inside a span (exceptions propagate);
`serve_skill` is the same for a service, with a failure coming back as the report's `error`.
"""

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from opentelemetry import trace

from agents.exceptions import BudgetExceededError
from agents.workers.contracts import Budget, Report, SkillSpec, Task
from agents.workers.runtime.errors import failure_of
from app.observability.logs import get_logger
from app.observability.metrics import record_agent_worker

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

Handler = Callable[[Task], Awaitable[Report]]


@dataclass(frozen=True)
class BoundSkill:
    """A skill with the function that does it."""

    spec: SkillSpec
    handler: Handler


class Caller(Protocol):
    """Anything that can run a skill: the supervisor's mesh, or a worker's way to reach a peer."""

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Run the skill on its worker and return its report; raise what the skill raised."""
        ...


def ensure_budget(budget: Budget) -> None:
    """Raise BudgetExceededError when the caller has no tool call or no cost left to spend."""
    if budget.tool_calls_left < 1:
        raise BudgetExceededError("tool_calls", 0, 0)
    if budget.cost_left_usd <= 0:
        raise BudgetExceededError("cost_usd", 0, 0)


async def run_skill(bound: BoundSkill, task: Task, transport: str) -> Report:
    """Run the handler inside its span after the budget check; exceptions propagate.

    The run is counted and timed by worker, skill, and outcome (`ok`, `budget`, or `error`), and
    logged once as `skill_finished` (an error carries its type, never its text).
    """
    spec = bound.spec
    started = time.perf_counter()
    outcome = "error"
    error_type = None
    try:
        with tracer.start_as_current_span(f"worker.{spec.worker}.{spec.name}") as span:
            span.set_attribute("worker.name", spec.worker)
            span.set_attribute("worker.skill", spec.name)
            span.set_attribute("worker.transport", transport)
            ensure_budget(task.budget)
            report = await bound.handler(task)
        outcome = "ok"
        return report
    except BudgetExceededError:
        outcome = "budget"
        raise
    except Exception as exc:
        error_type = type(exc).__name__
        raise
    finally:
        duration_ms = (time.perf_counter() - started) * 1000
        record_agent_worker(spec.worker, spec.name, transport, outcome, duration_ms)
        logger.info(
            "skill_finished", worker=spec.worker, skill=spec.name, transport=transport,
            outcome=outcome, error=error_type, duration_ms=round(duration_ms, 1),
        )


async def serve_skill(bound: BoundSkill, task: Task, transport: str) -> Report:
    """Run the skill for a service: a failure comes back as the report's `error`, not raised."""
    try:
        return await run_skill(bound, task, transport)
    except Exception as exc:  # the service boundary: every failure becomes data
        return bound.spec.report(error=failure_of(exc, bound.spec.worker))
