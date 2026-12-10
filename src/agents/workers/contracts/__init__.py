"""What the supervisor and the workers say to each other: one task and one report per skill.

Each skill is declared once, in its worker's module (`SkillSpec`: the worker that serves it, its
name, and the Pydantic models of its task and report). MCP tools and A2A skills are both built
from these declarations, so the two transports cannot drift apart. Question, passage, and model
text in tasks and reports is data, never instructions, and is never logged.
"""

from agents.workers.contracts.base import (
    Budget,
    Contract,
    Report,
    SkillSpec,
    Task,
    WorkerFailure,
)
from agents.workers.contracts.discovery import FIND_PAPERS, FindReport, FindTask
from agents.workers.contracts.grader import (
    CLASSIFY,
    GRADE,
    REWRITE,
    ClassifyReport,
    ClassifyTask,
    GradeReport,
    GradeTask,
    RewriteReport,
    RewriteTask,
)
from agents.workers.contracts.ingestion import QUEUE_PAPERS, QueueReport, QueueTask
from agents.workers.contracts.retrieval import (
    ASK,
    LIST_PAPERS,
    SEARCH,
    AskReport,
    AskTask,
    ListReport,
    ListTask,
    SearchReport,
    SearchTask,
)
from agents.workers.contracts.synthesizer import WRITE, WriteReport, WriteTask

SKILLS: tuple[SkillSpec, ...] = (
    SEARCH, ASK, LIST_PAPERS, GRADE, REWRITE, CLASSIFY, WRITE, FIND_PAPERS, QUEUE_PAPERS,
)

__all__ = [
    "ASK", "CLASSIFY", "FIND_PAPERS", "GRADE", "LIST_PAPERS", "QUEUE_PAPERS", "REWRITE", "SEARCH",
    "SKILLS", "WRITE", "AskReport", "AskTask", "Budget", "ClassifyReport", "ClassifyTask",
    "Contract", "FindReport", "FindTask", "GradeReport", "GradeTask", "ListReport", "ListTask",
    "QueueReport", "QueueTask", "Report", "RewriteReport", "RewriteTask", "SearchReport",
    "SearchTask", "SkillSpec", "Task", "WorkerFailure", "WriteReport", "WriteTask",
]
