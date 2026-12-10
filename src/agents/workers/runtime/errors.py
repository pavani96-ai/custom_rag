"""Failures that cross a transport: the typed `WorkerFailure`, and the exception it stands for.

`failure_of` describes an exception a skill raised; `raise_failure` raises it again on the
caller's side, so the supervisor handles one set of exceptions whether a worker runs in its
process or as a service.
"""

from typing import NoReturn

import structlog

from agents.llm.client import ModelOutputError
from agents.middleware.limits import BudgetExceededError
from agents.retrieval.client import RagError
from agents.workers.contracts import WorkerFailure

logger = structlog.get_logger(__name__)

WORKER_FAILED = "The {worker} worker could not complete the request."


class WorkerError(Exception):
    """A worker could not be reached, timed out, or failed in a way that has no better type.

    The message is safe to show: it names the worker and the problem, never user text.
    """


def failure_of(exc: Exception, worker: str) -> WorkerFailure:
    """Describe an exception a skill raised; an unexpected one is logged and gets a fixed text."""
    if isinstance(exc, RagError):
        return WorkerFailure(kind="rag", message=str(exc), status=exc.status_code)
    if isinstance(exc, ModelOutputError):
        return WorkerFailure(kind="model_output", message=str(exc), stage=exc.stage)
    if isinstance(exc, BudgetExceededError):
        return WorkerFailure(kind="budget", message=str(exc), cap=exc.cap)
    logger.error("worker_skill_failed", worker=worker, error=type(exc).__name__)
    return WorkerFailure(kind="other", message=WORKER_FAILED.format(worker=worker))


def raise_failure(failure: WorkerFailure) -> NoReturn:
    """Raise the exception a WorkerFailure stands for."""
    if failure.kind == "rag":
        raise RagError(failure.message, failure.status)
    if failure.kind == "model_output":
        raise ModelOutputError(failure.stage or "unknown")
    if failure.kind == "budget":
        raise BudgetExceededError(failure.cap or "tool_calls", 0, 0)
    raise WorkerError(failure.message)
