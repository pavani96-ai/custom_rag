"""`A2aPeers`: a worker's side of a delegation, a skill sent to a peer as an A2A task.

The peer's agent card is fetched once; the task is one DataPart `{"skill", "task"}` and the report
comes back as the task's artifact. The trace context goes in `traceparent`; the budget is inside
the task. A timeout, a refused task, or a peer that does not answer is a `WorkerError` naming the
peer; a peer that could not be connected to is tried again with backoff (as in `RemoteMesh`), a
peer that timed out after connecting is not.
"""

import asyncio
from uuid import uuid4

import httpx
from a2a import client as a2a_client
from a2a.client.client import Client
from a2a.types import AgentCard, DataPart, Message, Part, Role, TaskState
from opentelemetry import trace

from agents.exceptions import WorkerError
from agents.middleware.retry import Sleep, retry_unreached
from agents.workers.contracts import Report, SkillSpec, Task
from agents.workers.directory import worker_url
from agents.workers.runtime import raise_failure
from agents.workers.transport import common
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


class A2aPeers:
    """Sends a skill to a peer worker as an A2A task. A worker's side of a delegation."""

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        """Keep the settings and the optional test transport; cards are fetched once each."""
        self._settings = settings
        self._transport = transport
        self._retry = common.worker_retry_policy(settings)
        self._sleep = sleep
        self._cards: dict[str, AgentCard] = {}

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Send the task to the peer; return its report or raise what the skill raised."""
        with tracer.start_as_current_span(f"a2a.send.{spec.worker}.{spec.name}") as span:
            span.set_attribute("worker.name", spec.worker)
            span.set_attribute("worker.skill", spec.name)
            span.set_attribute("worker.transport", "a2a")
            report = await retry_unreached(
                lambda: self._send(spec, task), self._retry, self._sleep,
                service=spec.worker, operation=spec.name,
            )
        if report.error is not None:
            raise_failure(report.error)
        return report

    async def _send[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Resolve the peer's card, send one non-streaming message, and read its artifact."""
        seconds = self._settings.agent_peer_timeout_seconds
        base = worker_url(self._settings, spec.worker)
        headers = common.trace_headers()
        context = a2a_client.ClientCallContext(state={"http_kwargs": {"headers": headers}})
        try:
            async with httpx.AsyncClient(
                timeout=common.timeout_for(seconds, self._settings), transport=self._transport,
            ) as http:
                resolver = a2a_client.A2ACardResolver(http, base)
                card = self._cards.get(base) or await resolver.get_agent_card()
                self._cards[base] = card
                config = a2a_client.ClientConfig(httpx_client=http, streaming=False)
                client = a2a_client.ClientFactory(config).create(card)
                return await self._first_report(client, spec, task, context)
        except (httpx.TimeoutException, a2a_client.A2AClientTimeoutError) as exc:
            if common.never_arrived(exc):
                raise common.unreachable(spec.worker, exc) from exc
            message = common.TIMED_OUT.format(worker=spec.worker, seconds=seconds)
            raise WorkerError(message) from exc
        except (a2a_client.A2AClientError, httpx.HTTPError, OSError) as exc:
            logger.warning("peer_call_failed", worker=spec.worker, error=type(exc).__name__)
            raise common.unreachable(spec.worker, exc) from exc

    async def _first_report[T: Task, R: Report](
        self, client: Client, spec: SkillSpec[T, R], task: T, context: a2a_client.ClientCallContext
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
        raise WorkerError(common.REFUSED.format(worker=spec.worker, skill=spec.name))

    async def aclose(self) -> None:
        """Close nothing: each call opens and closes its own HTTP client."""
