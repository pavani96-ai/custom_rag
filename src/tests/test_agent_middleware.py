"""Tests for the per-question caps and the node wrapper."""

from collections.abc import Mapping
from typing import Any

import pytest

from agents.exceptions import BudgetExceededError
from agents.middleware.limits import Limits, Usage, check_budget
from agents.middleware.node import StateUpdate, guarded_node

LIMITS = Limits(max_steps=3, max_tool_calls=2, max_cost_usd=0.10)


EACH_CAP_STOPS_THE_QUESTION_CASES = [
        (Usage(steps=3), "steps"),
        (Usage(tool_calls=2), "tool_calls"),
        (Usage(cost_usd=0.10), "cost_usd"),
    ]


def test_each_cap_stops_the_question() -> None:
    """Reaching any cap raises with that cap's name."""
    for usage, cap in EACH_CAP_STOPS_THE_QUESTION_CASES:
        with pytest.raises(BudgetExceededError) as caught:
            check_budget(usage, LIMITS)
        assert caught.value.cap == cap


async def echo(state: Mapping[str, Any]) -> StateUpdate:
    """A node that returns a fixed update."""
    return {"done": True}


@pytest.mark.anyio
async def test_guarded_node_refuses_past_a_cap() -> None:
    """A node does not run once the question used up its steps."""
    with pytest.raises(BudgetExceededError):
        await guarded_node("echo", LIMITS)(echo)({"steps": 3})


@pytest.mark.anyio
async def test_each_node_and_skill_run_is_logged_as_passed_or_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A node logs `node_finished` or `node_failed`; a skill run logs `skill_finished` with its
    outcome and error type, and no log line carries user text."""
    from agents.exceptions import RagError
    from agents.workers import contracts
    from agents.workers.runtime.execution import BoundSkill, run_skill

    async def boom(state: Mapping[str, Any]) -> StateUpdate:
        """A node that fails."""
        raise RagError("secret question text")

    async def fail(task: contracts.Task) -> contracts.Report:
        """A skill handler that fails."""
        raise RagError("secret question text")

    task = contracts.ListTask(
        budget=contracts.Budget(tool_calls_left=5, cost_left_usd=0.5),
        collection_id="00000000-0000-4000-8000-000000000001",
    )
    caplog.set_level("INFO")
    await guarded_node("echo", LIMITS)(echo)({})
    with pytest.raises(RagError):
        await guarded_node("boom", LIMITS)(boom)({})
    with pytest.raises(RagError):
        await run_skill(BoundSkill(contracts.LIST_PAPERS, fail), task, "mcp")

    text = caplog.text
    assert "node_finished" in text and "node_failed" in text
    assert "skill_finished" in text and '"outcome": "error"' in text and "RagError" in text
    assert "secret question text" not in text
