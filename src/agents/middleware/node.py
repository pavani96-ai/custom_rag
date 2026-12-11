"""The wrapper every graph node runs in: cap check, span, timing log, and step count."""

import functools
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from opentelemetry import trace

from agents.middleware.limits import Limits, Usage, check_budget
from app.observability.logs import get_logger
from app.observability.metrics import record_agent_node

StateUpdate = dict[str, Any]


class Node[S](Protocol):
    """A graph node: takes the state (named `state`, as LangGraph expects), returns an update."""

    def __call__(self, state: S) -> Awaitable[StateUpdate]:
        """Run the node on the state."""
        ...


logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


def usage_of(state: Mapping[str, Any]) -> Usage:
    """Read what the question has used so far from the graph state."""
    return Usage(
        steps=state.get("steps", 0),
        tool_calls=state.get("tool_calls", 0),
        cost_usd=state.get("cost_usd", 0.0),
    )


def guarded_node[S: Mapping[str, Any]](
    name: str, limits: Limits, capped: bool = True
) -> Callable[[Node[S]], Node[S]]:
    """Wrap a node: refuse it past a cap, trace and time it, and count it as a step.

    `capped=False` is for housekeeping after the answer exists (saving the turn to the
    conversation): it is traced and timed but never refused and never counted, so a question that
    used its last step cannot lose its answer to it.
    """

    def decorate(node: Node[S]) -> Node[S]:
        """Return the wrapped node."""

        @functools.wraps(node)
        async def run(state: S) -> StateUpdate:
            """Run the node inside its span and add one step to the state."""
            usage = usage_of(state)
            if capped:
                check_budget(usage, limits)
            started = time.perf_counter()
            outcome = "error"
            try:
                with tracer.start_as_current_span(f"node.{name}") as span:
                    span.set_attribute("node.step", usage.steps + 1)
                    update = await node(state)
                outcome = "ok"
            except Exception as exc:
                logger.warning(
                    "node_failed", node=name, step=usage.steps + 1, error=type(exc).__name__
                )
                raise
            finally:
                duration_ms = round((time.perf_counter() - started) * 1000, 1)
                record_agent_node(name, outcome, duration_ms)
            logger.info("node_finished", node=name, step=usage.steps + 1, duration_ms=duration_ms)
            return {**update, "steps": usage.steps + 1} if capped else update

        return run

    return decorate
