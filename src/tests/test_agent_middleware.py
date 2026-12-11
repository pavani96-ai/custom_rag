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
