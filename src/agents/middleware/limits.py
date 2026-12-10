"""Per-question caps on steps, tool calls, and cost. Every agent node is checked here."""

from dataclasses import dataclass
from typing import Self

from app.config.settings import Settings


class BudgetExceededError(Exception):
    """A question used up one of its caps; the graph stops and answers with what it has."""

    def __init__(self, cap: str, used: float, limit: float) -> None:
        """Record which cap was hit and by how much."""
        super().__init__(f"{cap} cap reached ({used} of {limit})")
        self.cap = cap
        self.used = used
        self.limit = limit


@dataclass(frozen=True)
class Limits:
    """The caps for one question, read from settings."""

    max_steps: int
    max_tool_calls: int
    max_cost_usd: float

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build the caps from settings."""
        return cls(
            settings.agent_max_steps, settings.agent_max_tool_calls, settings.agent_max_cost_usd
        )


@dataclass(frozen=True)
class Usage:
    """What a question has used so far, as recorded in the graph state."""

    steps: int = 0
    tool_calls: int = 0
    cost_usd: float = 0.0


def check_budget(usage: Usage, limits: Limits) -> None:
    """Raise BudgetExceededError when another step would go past a cap."""
    if usage.steps >= limits.max_steps:
        raise BudgetExceededError("steps", usage.steps, limits.max_steps)
    if usage.tool_calls >= limits.max_tool_calls:
        raise BudgetExceededError("tool_calls", usage.tool_calls, limits.max_tool_calls)
    if usage.cost_usd >= limits.max_cost_usd:
        raise BudgetExceededError("cost_usd", usage.cost_usd, limits.max_cost_usd)
