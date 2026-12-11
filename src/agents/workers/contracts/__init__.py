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
from agents.workers.contracts.discovery import (
    FIND_PAPERS,
    GET_PAPER,
    SEARCH_ARXIV,
    FindReport,
    FindTask,
    GetPaperReport,
    GetPaperTask,
    SearchArxivReport,
    SearchArxivTask,
)
from agents.workers.contracts.grader import (
    CLASSIFY,
    CONDENSE,
    GRADE,
    REWRITE,
    SUMMARIZE,
    ClassifyReport,
    ClassifyTask,
    CondenseReport,
    CondenseTask,
    GradeReport,
    GradeTask,
    RewriteReport,
    RewriteTask,
    SummarizeReport,
    SummarizeTask,
)
from agents.workers.contracts.ingestion import (
    INGEST_PAPER,
    INGEST_STATUS,
    QUEUE_PAPERS,
    RECONCILE_PAPERS,
    IngestPaperReport,
    IngestPaperTask,
    IngestStatusReport,
    IngestStatusTask,
    QueueReport,
    QueueTask,
    ReconcileReport,
    ReconcileTask,
)
from agents.workers.contracts.retrieval import (
    ASK,
    GET_COLLECTION,
    LIST_PAPERS,
    SEARCH,
    WHO_AM_I,
    AskReport,
    AskTask,
    CollectionReport,
    CollectionTask,
    ListReport,
    ListTask,
    SearchReport,
    SearchTask,
    WhoReport,
    WhoTask,
)
from agents.workers.contracts.synthesizer import (
    CHECK_CITATIONS,
    WRITE,
    CheckReport,
    CheckTask,
    WriteReport,
    WriteTask,
)

SKILLS: tuple[SkillSpec, ...] = (
    SEARCH, ASK, LIST_PAPERS, GRADE, REWRITE, CLASSIFY, CONDENSE, SUMMARIZE, WRITE,
    CHECK_CITATIONS, FIND_PAPERS, SEARCH_ARXIV, GET_PAPER, QUEUE_PAPERS, INGEST_PAPER,
    INGEST_STATUS, RECONCILE_PAPERS, WHO_AM_I, GET_COLLECTION,
)

__all__ = [
    "ASK", "CHECK_CITATIONS", "CLASSIFY", "CONDENSE", "FIND_PAPERS", "GET_COLLECTION", "GET_PAPER",
    "GRADE",
    "INGEST_PAPER", "INGEST_STATUS", "LIST_PAPERS", "QUEUE_PAPERS", "RECONCILE_PAPERS", "REWRITE",
    "SEARCH",
    "SEARCH_ARXIV", "SKILLS", "SUMMARIZE", "WHO_AM_I", "WRITE", "AskReport", "AskTask", "Budget",
    "CheckReport", "CheckTask", "ClassifyReport", "ClassifyTask", "CollectionReport",
    "CollectionTask", "CondenseReport",
    "CondenseTask", "Contract", "FindReport", "FindTask", "GetPaperReport", "GetPaperTask",
    "GradeReport", "GradeTask", "IngestPaperReport", "IngestPaperTask", "IngestStatusReport",
    "IngestStatusTask", "ListReport", "ListTask", "QueueReport", "QueueTask", "ReconcileReport",
    "ReconcileTask", "Report",
    "RewriteReport", "RewriteTask", "SearchArxivReport", "SearchArxivTask", "SearchReport",
    "SearchTask", "SkillSpec", "SummarizeReport", "SummarizeTask", "Task", "WhoReport",
    "WhoTask", "WorkerFailure", "WriteReport", "WriteTask",
]
