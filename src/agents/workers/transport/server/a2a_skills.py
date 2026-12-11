"""Serve the skills over A2A: the executor that runs a named skill, and the agent card.

An A2A task is one DataPart `{"skill": name, "task": {...}}`; the result is one DataPart artifact
holding the report. A message that is not a task for a known skill fails the task.
"""

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentSkill, DataPart, Part, TextPart
from pydantic import ValidationError

from agents.workers.contracts import Task
from agents.workers.directory import DESCRIPTIONS, worker_url
from agents.workers.runtime import BoundSkill, serve_skill
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)

CARD_VERSION = "1"
JSON_MODE = "application/json"
BAD_TASK = "The task must be a DataPart with a known skill and a valid task."


class SkillExecutor(AgentExecutor):
    """Runs the skill an A2A message names and returns its report as the task's artifact."""

    def __init__(self, skills: list[BoundSkill]) -> None:
        """Index the skills by name."""
        self._skills = {bound.spec.name: bound for bound in skills}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Read the DataPart, run the skill, and complete the task with the report."""
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")
        parsed = self._parse(context)
        if parsed is None:
            await updater.failed(updater.new_agent_message([Part(root=TextPart(text=BAD_TASK))]))
            logger.warning("a2a_task_refused")
            return
        bound, task = parsed
        report = await serve_skill(bound, task, "a2a")
        await updater.add_artifact(
            [Part(root=DataPart(data=report.model_dump(mode="json")))], name="report"
        )
        await updater.complete()

    def _parse(self, context: RequestContext) -> tuple[BoundSkill, Task] | None:
        """Return the skill and its validated task, or None when the message is not a task."""
        for part in context.message.parts if context.message else []:
            data = part.root.data if isinstance(part.root, DataPart) else None
            bound = self._skills.get(str(data.get("skill"))) if data else None
            if data is None or bound is None:
                return None
            try:
                return bound, bound.spec.task.model_validate(data.get("task"))
            except ValidationError:
                return None
        return None

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancelling is not supported: a skill is one short call."""
        raise NotImplementedError


def agent_card(worker: str, skills: list[BoundSkill], settings: Settings) -> AgentCard:
    """Return the worker's A2A card: its name, address, and one skill per tool."""
    return AgentCard(
        name=f"querymesh-{worker}", description=DESCRIPTIONS[worker],
        url=f"{worker_url(settings, worker)}/", version=CARD_VERSION,
        default_input_modes=[JSON_MODE], default_output_modes=[JSON_MODE],
        capabilities=AgentCapabilities(streaming=False),
        skills=[
            AgentSkill(
                id=bound.spec.name, name=bound.spec.name, description=bound.spec.description,
                tags=[worker],
            )
            for bound in skills
        ],
    )
