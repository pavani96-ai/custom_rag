"""`RemoteMesh`: the supervisor's side of a call, a skill run as an MCP tool on a worker service.

The call carries the caller's trace context (`traceparent`) and the signed-in user's token (so the
retrieval worker calls the RAG as that user). It has a timeout from settings and is not retried
here: a model call is not free to repeat, and the RAG client retries its own calls.
"""

from datetime import timedelta

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from opentelemetry import trace

from agents.exceptions import WorkerError
from agents.retrieval.auth import current_user_token
from agents.workers.contracts import Report, SkillSpec, Task
from agents.workers.directory import worker_url
from agents.workers.runtime import raise_failure
from agents.workers.transport.common import BEARER, REFUSED, UNREACHABLE, timeout_for, trace_headers
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


class RemoteMesh:
    """Runs skills on the worker services over MCP. The supervisor's side of a call."""

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        """Keep the settings; `transport` replaces the network layer (tests route to the apps)."""
        self._settings = settings
        self._transport = transport

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Call the skill's MCP tool on its worker; return its report or raise what it raised."""
        with tracer.start_as_current_span(f"mesh.call.{spec.worker}.{spec.name}") as span:
            span.set_attribute("worker.name", spec.worker)
            span.set_attribute("worker.skill", spec.name)
            span.set_attribute("worker.transport", "mcp")
            report = await self._call_tool(spec, task)
        if report.error is not None:
            raise_failure(report.error)
        return report

    async def _call_tool[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Open a session, call the tool once, and validate the report."""
        seconds = self._settings.agent_worker_timeout_seconds
        headers = trace_headers()
        if token := current_user_token():
            headers["Authorization"] = BEARER.format(token=token)
        url = f"{worker_url(self._settings, spec.worker)}/mcp/"
        client = httpx.AsyncClient(
            headers=headers, timeout=timeout_for(seconds, self._settings),
            transport=self._transport, follow_redirects=True,
        )
        try:
            async with client, streamable_http_client(url, http_client=client) as (read, write, _):
                async with ClientSession(
                    read, write, read_timeout_seconds=timedelta(seconds=seconds)
                ) as session:
                    await session.initialize()
                    result = await session.call_tool(
                        spec.name, {"task": task.model_dump(mode="json")}
                    )
        except (httpx.HTTPError, McpError, OSError, TimeoutError, ExceptionGroup) as exc:
            logger.warning("worker_call_failed", worker=spec.worker, error=type(exc).__name__)
            raise WorkerError(UNREACHABLE.format(worker=spec.worker)) from exc
        if result.isError or result.structuredContent is None:
            raise WorkerError(REFUSED.format(worker=spec.worker, skill=spec.name))
        return spec.report.model_validate(result.structuredContent)

    async def aclose(self) -> None:
        """Close nothing: each call opens and closes its own session."""
