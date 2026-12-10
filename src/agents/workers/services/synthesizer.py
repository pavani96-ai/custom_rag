"""The synthesizer worker: write the cited answer and reject a citation that is not a passage."""

from agents.llm.client import AgentLlm, ModelOutputError
from agents.llm.synthesis import CitationError, write_answer
from agents.workers.contracts import WRITE, WriteReport, WriteTask
from agents.workers.runtime import BoundSkill
from app.config.settings import Settings


class SynthesizerWorker:
    """The answer model, and the check that an answer cites only passages it was given."""

    def __init__(self, llm: AgentLlm, settings: Settings) -> None:
        """Keep the answer model and the settings."""
        self._llm = llm
        self._settings = settings

    def skills(self) -> list[BoundSkill]:
        """Return the skills this worker serves."""
        return [BoundSkill(WRITE, self.write)]

    async def write(self, task: WriteTask) -> WriteReport:
        """Write the answer; a bad citation or an unusable reply is an outcome, not an error."""
        try:
            answer, cost = await write_answer(
                self._llm, task.question, task.passages, task.missing, self._settings
            )
        except CitationError:
            return WriteReport(outcome="citation_rejected")
        except ModelOutputError:
            return WriteReport(outcome="unusable")
        return WriteReport(outcome="answered", answer=answer, cost_usd=cost)
