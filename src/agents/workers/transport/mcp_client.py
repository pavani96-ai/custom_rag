"""`RemoteMesh`: the supervisor's side of a call, a skill run as an MCP tool on a worker service.

The call carries the caller's trace context (`traceparent`) and the signed-in user's token (so the
retrieval worker calls the RAG as that user). It has a timeout from settings. A call that could
not connect (the worker is down or restarting) is tried again with backoff; a call that reached
the worker and timed out is not, since a model call is not free to repeat.
"""

import asyncio
from datetime import timedelta

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from opentelemetry import trace

from agents.exceptions import WorkerError
from agents.middleware.retry import Sleep, retry_unreached
from agents.retrieval.auth import current_user_token
from agents.workers.contracts import Report, SkillSpec, Task
from agents.workers.directory import worker_url
from agents.workers.runtime import raise_failure
from agents.workers.transport import common
from app.config.settings import Settings
from app.observability.logs import get_logger

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)


class RemoteMesh:
    """Runs skills on the worker services over MCP. The supervisor's side of a call."""

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        """Keep the settings; `transport` replaces the network layer (tests route to the apps)."""
        self._settings = settings
        self._transport = transport
        self._retry = common.worker_retry_policy(settings)
        self._sleep = sleep

    async def call[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Call the skill's MCP tool on its worker; return its report or raise what it raised."""
        with tracer.start_as_current_span(f"mesh.call.{spec.worker}.{spec.name}") as span:
            span.set_attribute("worker.name", spec.worker)
            span.set_attribute("worker.skill", spec.name)
            span.set_attribute("worker.transport", "mcp")
            report = await retry_unreached(
                lambda: self._call_tool(spec, task), self._retry, self._sleep,
                service=spec.worker, operation=spec.name,
            )
        if report.error is not None:
            raise_failure(report.error)
        return report

    async def _call_tool[T: Task, R: Report](self, spec: SkillSpec[T, R], task: T) -> R:
        """Open a session, call the tool once, and validate the report."""
        seconds = self._settings.agent_worker_timeout_seconds
        headers = common.trace_headers()
        if token := current_user_token():
            headers["Authorization"] = common.BEARER.format(token=token)
        url = f"{worker_url(self._settings, spec.worker)}/mcp/"
        client = httpx.AsyncClient(
            headers=headers, timeout=common.timeout_for(seconds, self._settings),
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
            raise common.unreachable(spec.worker, exc) from exc
        if result.isError or result.structuredContent is None:
            raise WorkerError(common.REFUSED.format(worker=spec.worker, skill=spec.name))
        return spec.report.model_validate(result.structuredContent)

    async def aclose(self) -> None:
        """Close nothing: each call opens and closes its own session."""
