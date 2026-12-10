"""`LocalMesh`: the workers run in the calling process and a call is a function call.

Used by the CLI, the evals, and the tests. The supervisor cannot tell it from `RemoteMesh`.
"""

from agents.workers.contracts import Report, SkillSpec, Task
from agents.workers.runtime.execution import BoundSkill, run_skill


class LocalMesh:
    """Runs skills in this process: the workers are plain objects and a call is a function call.

    Used by the CLI, the evals, and the tests. The supervisor cannot tell it from `RemoteMesh`.
    """

    def __init__(self) -> None:
        """Start with no skills; the wiring registers each worker's."""
        self._skills: dict[tuple[str, str], BoundSkill] = {}

    def register(self, skills: list[BoundSkill]) -> None:
        """Add a worker's skills."""
        for bound in skills:
            self._skills[(bound.spec.worker, bound.spec.name)] = bound

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Run the skill in this process inside its span."""
        report = await run_skill(self._skills[(spec.worker, spec.name)], task, "local")
        assert isinstance(report, spec.report)
        return report

    async def aclose(self) -> None:
        """Close nothing: the wiring owns the clients."""
