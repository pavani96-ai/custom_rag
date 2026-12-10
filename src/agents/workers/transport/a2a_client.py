"""`A2aPeers`: a worker's side of a delegation, a skill sent to a peer as an A2A task.

The peer's agent card is fetched once; the task is one DataPart `{"skill", "task"}` and the report
comes back as the task's artifact. The trace context goes in `traceparent`; the budget is inside
the task. A timeout, a refused task, or a peer that does not answer is a `WorkerError` naming the
peer.
"""

from uuid import uuid4

import httpx
import structlog
from a2a.client import (
    A2ACardResolver,
    A2AClientError,
    A2AClientTimeoutError,
    ClientCallContext,
    ClientConfig,
    ClientFactory,
)
from a2a.client.client import Client
from a2a.types import AgentCard, DataPart, Message, Part, Role, TaskState
from opentelemetry import trace

from agents.workers.contracts import Report, SkillSpec, Task
from agents.workers.directory import worker_url
from agents.workers.runtime import WorkerError, raise_failure
from agents.workers.transport.common import (
    REFUSED,
    TIMED_OUT,
    UNREACHABLE,
    timeout_for,
    trace_headers,
)
from app.config.settings import Settings

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class A2aPeers:
    """Sends a skill to a peer worker as an A2A task. A worker's side of a delegation."""

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        """Keep the settings and the optional test transport; cards are fetched once each."""
        self._settings = settings
        self._transport = transport
        self._cards: dict[str, AgentCard] = {}

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Send the task to the peer; return its report or raise what the skill raised."""
        with tracer.start_as_current_span(f"a2a.send.{spec.worker}.{spec.name}") as span:
            span.set_attribute("worker.name", spec.worker)
            span.set_attribute("worker.skill", spec.name)
            span.set_attribute("worker.transport", "a2a")
            report = await self._send(spec, task)
        if report.error is not None:
            raise_failure(report.error)
        return report

    async def _send[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Resolve the peer's card, send one non-streaming message, and read its artifact."""
        seconds = self._settings.agent_peer_timeout_seconds
        base = worker_url(self._settings, spec.worker)
        context = ClientCallContext(state={"http_kwargs": {"headers": trace_headers()}})
        try:
            async with httpx.AsyncClient(
                timeout=timeout_for(seconds, self._settings), transport=self._transport,
            ) as http:
                card = self._cards.get(base) or await A2ACardResolver(http, base).get_agent_card()
                self._cards[base] = card
                config = ClientConfig(httpx_client=http, streaming=False)
                client = ClientFactory(config).create(card)
                return await self._first_report(client, spec, task, context)
        except (httpx.TimeoutException, A2AClientTimeoutError) as exc:
            message = TIMED_OUT.format(worker=spec.worker, seconds=seconds)
            raise WorkerError(message) from exc
        except (A2AClientError, httpx.HTTPError, OSError) as exc:
            logger.warning("peer_call_failed", worker=spec.worker, error=type(exc).__name__)
            raise WorkerError(UNREACHABLE.format(worker=spec.worker)) from exc

    async def _first_report[T: Task, R: Report](
        self, client: Client, spec: SkillSpec[T, R], task: T, context: ClientCallContext
    ) -> R:
        """Send the task message and return the report the peer put in its result artifact."""
        data = {"skill": spec.name, "task": task.model_dump(mode="json")}
        message = Message(
            role=Role.user, message_id=uuid4().hex, parts=[Part(root=DataPart(data=data))]
        )
        async for event in client.send_message(message, context=context):
            if isinstance(event, tuple) and event[0].status.state == TaskState.completed:
                for artifact in event[0].artifacts or []:
                    for part in artifact.parts:
                        if isinstance(part.root, DataPart):
                            return spec.report.model_validate(part.root.data)
        raise WorkerError(REFUSED.format(worker=spec.worker, skill=spec.name))

    async def aclose(self) -> None:
        """Close nothing: each call opens and closes its own HTTP client."""
