"""The grader worker: grade passages, rewrite queries, classify questions, ask for papers, and
keep conversation memory (condense a follow-up, summarize older turns).

Grading, rewriting, and classifying are small-model calls. When the grade says what is missing is
probably in papers the collection lacks, the grader hands the search to Discovery itself over
A2A, carrying the budget it has left (peer delegation: the supervisor is not in the middle).
A failed delegation does not lose the grade: the report says so in `peer_error`.
"""


from agents.exceptions import BudgetExceededError, ModelOutputError, WorkerError
from agents.llm.client import AgentLlm
from agents.llm.grading import Grading, classify_question, grade_passages, rewrite_query
from agents.llm.history import condense_question, summarize_turns
from agents.workers import contracts
from agents.workers.runtime import BoundSkill, Caller
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)


class GraderWorker:
    """Small-model judgement for the loop, and the one worker that may delegate to Discovery."""

    def __init__(self, llm: AgentLlm, settings: Settings, peers: Caller | None) -> None:
        """Keep the model, the settings, and the way to reach Discovery (None: no delegation)."""
        self._llm = llm
        self._settings = settings
        self._peers = peers

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [
            BoundSkill(contracts.GRADE, self.grade), BoundSkill(contracts.REWRITE, self.rewrite),
            BoundSkill(contracts.CLASSIFY, self.classify),
            BoundSkill(contracts.CONDENSE, self.condense),
            BoundSkill(contracts.SUMMARIZE, self.summarize),
        ]

    async def grade(self, task: contracts.GradeTask) -> contracts.GradeReport:
        """Keep the relevant passages; delegate the paper search when it is asked for and needed."""
        grading = await grade_passages(self._llm, task.question, task.passages, self._settings)
        report = contracts.GradeReport(
            relevant=grading.relevant, sufficient=grading.sufficient, missing=grading.missing,
            needs_papers=grading.needs_papers, cost_usd=grading.cost_usd,
        )
        if grading.needs_papers and task.can_discover and self._peers is not None:
            return await self._delegate(task, grading, report)
        return report

    async def _delegate(
        self, task: contracts.GradeTask, grading: Grading, report: contracts.GradeReport
    ) -> contracts.GradeReport:
        """Ask Discovery for the missing papers over A2A and fold its outcome into the report."""
        find = contracts.FindTask(
            budget=task.budget.after(1, grading.cost_usd), collection_id=task.collection_id,
            question=task.question, missing=grading.missing,
        )
        assert self._peers is not None  # checked by the caller
        try:
            found = await self._peers.call(contracts.FIND_PAPERS, find)
        except BudgetExceededError:
            raise
        except (WorkerError, ModelOutputError) as exc:
            logger.warning("delegation_failed", peer="discovery", error=type(exc).__name__)
            update = {"delegated": True, "tool_calls_used": 1, "peer_error": str(exc)}
            return report.model_copy(update=update)
        update = {
            "delegated": True, "pending_papers": found.queued_papers,
            "tool_calls_used": 1 + found.tool_calls_used,
            "cost_usd": report.cost_usd + found.cost_usd,
        }
        return report.model_copy(update=update)

    async def rewrite(self, task: contracts.RewriteTask) -> contracts.RewriteReport:
        """Write a new query for what the passages did not cover."""
        query, cost = await rewrite_query(
            self._llm, task.question, task.tried, task.missing, self._settings
        )
        return contracts.RewriteReport(query=query, cost_usd=cost)

    async def classify(self, task: contracts.ClassifyTask) -> contracts.ClassifyReport:
        """Say whether the question is a simple lookup or needs the research loop."""
        route, cost = await classify_question(self._llm, task.question)
        return contracts.ClassifyReport(route=route, cost_usd=cost)

    async def condense(self, task: contracts.CondenseTask) -> contracts.CondenseReport:
        """Rewrite a follow-up as a standalone question."""
        question, cost = await condense_question(
            self._llm, task.question, task.summary, task.turns, self._settings
        )
        return contracts.CondenseReport(question=question, cost_usd=cost)

    async def summarize(self, task: contracts.SummarizeTask) -> contracts.SummarizeReport:
        """Fold the turns into the rolling summary."""
        summary, cost = await summarize_turns(
            self._llm, task.summary, task.turns, self._settings
        )
        return contracts.SummarizeReport(summary=summary, cost_usd=cost)
