"""Failures that cross a transport: the typed `WorkerFailure`, and the exception it stands for.

`failure_of` describes an exception a skill raised; `raise_failure` raises it again on the
caller's side, so the supervisor handles one set of exceptions whether a worker runs in its
process or as a service.
"""

from typing import NoReturn

from agents import exceptions
from agents.workers.contracts import WorkerFailure
from app.observability.logs import get_logger

logger = get_logger(__name__)

WORKER_FAILED = "The {worker} worker could not complete the request."


def failure_of(exc: Exception, worker: str) -> WorkerFailure:
    """Describe an exception a skill raised; an unexpected one is logged and gets a fixed text."""
    if isinstance(exc, exceptions.RagError):
        return WorkerFailure(kind="rag", message=str(exc), status=exc.status_code)
    if isinstance(exc, exceptions.ModelOutputError):
        return WorkerFailure(kind="model_output", message=str(exc), stage=exc.stage)
    if isinstance(exc, exceptions.BudgetExceededError):
        return WorkerFailure(kind="budget", message=str(exc), cap=exc.cap)
    if isinstance(exc, exceptions.ArxivError):  # its messages carry a status or cause, no user text
        return WorkerFailure(kind="other", message=str(exc))
    logger.error("worker_skill_failed", worker=worker, error=type(exc).__name__)
    return WorkerFailure(kind="other", message=WORKER_FAILED.format(worker=worker))


def raise_failure(failure: WorkerFailure) -> NoReturn:
    """Raise the exception a WorkerFailure stands for."""
    if failure.kind == "rag":
        raise exceptions.RagError(failure.message, failure.status)
    if failure.kind == "model_output":
        raise exceptions.ModelOutputError(failure.stage or "unknown")
    if failure.kind == "budget":
        raise exceptions.BudgetExceededError(failure.cap or "tool_calls", 0, 0)
    raise exceptions.WorkerError(failure.message)
