"""The shared pieces of every skill declaration: budget, failure, task and report bases, spec.

A task carries the budget the caller has left; a report says what the call spent and, when the
skill failed, a typed `error` (a transport carries it as data and the caller raises it again).
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """Base of every task and report: immutable, and no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Budget(Contract):
    """What the caller has left of the question's caps; a worker spends from it and passes the
    rest on when it delegates (the plan: a hop "carries the remaining step budget")."""

    tool_calls_left: int
    cost_left_usd: float

    def after(self, tool_calls: int, cost_usd: float) -> "Budget":
        """Return the budget with the calls and the cost spent so far taken off."""
        return Budget(
            tool_calls_left=self.tool_calls_left - tool_calls,
            cost_left_usd=self.cost_left_usd - cost_usd,
        )


class WorkerFailure(Contract):
    """Why a skill failed, in a form that crosses a transport. The message is safe to show."""

    kind: Literal["rag", "model_output", "budget", "other"]
    message: str
    status: int | None = None  # the RAG's HTTP status, for kind "rag"
    stage: str | None = None  # the model stage, for kind "model_output"
    cap: str | None = None  # the cap name, for kind "budget"


class Task(Contract):
    """Base of every task: the budget the caller has left."""

    budget: Budget


class Report(Contract):
    """Base of every report: what the call spent, and why it failed (None when it did not)."""

    cost_usd: float = 0.0  # this call's model cost, delegated calls included
    tool_calls_used: int = 0  # calls made on the caller's behalf inside this one, delegated too
    error: WorkerFailure | None = None


@dataclass(frozen=True)
class SkillSpec[T: Task, R: Report]:
    """One skill: the worker that serves it, its name, what the agent reads, and its models."""

    worker: str
    name: str
    description: str
    task: type[T]
    report: type[R]
