"""One worker as a service: FastMCP tools, an A2A endpoint and card, and a health route.

`build_worker_app` serves the same skills on both transports from their one declaration: an MCP
tool per skill at `/mcp/` (stateless streamable HTTP, JSON responses, Host header checked against
the worker registry), and the A2A JSON-RPC endpoint at `/` with the agent card at
`/.well-known/agent-card.json`. There is no sign-in of its own: a worker is reachable only from
the local network (the same rule as `app/mcp`).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from a2a.server.apps import A2AFastAPIApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from agents.workers.directory import DESCRIPTIONS, allowed_hosts
from agents.workers.runtime import BoundSkill
from agents.workers.transport.server.a2a_skills import SkillExecutor, agent_card
from agents.workers.transport.server.mcp_tools import register_tool
from agents.workers.transport.server.middleware import TraceMiddleware
from app.config.settings import Settings


def build_worker_app(worker: str, skills: list[BoundSkill], settings: Settings) -> FastAPI:
    """Return the worker's ASGI app: MCP at /mcp/, A2A at / and the card, /health."""
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts(settings),
    )
    mcp = FastMCP(
        f"querymesh-{worker}", instructions=DESCRIPTIONS[worker], stateless_http=True,
        json_response=True, streamable_http_path="/", transport_security=security,
    )
    for bound in skills:
        register_tool(mcp, bound)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """Run the MCP session manager for the life of the app."""
        async with mcp.session_manager.run():
            yield

    handler = DefaultRequestHandler(
        agent_executor=SkillExecutor(skills), task_store=InMemoryTaskStore()
    )
    card = agent_card(worker, skills, settings)
    app = A2AFastAPIApplication(agent_card=card, http_handler=handler).build(lifespan=lifespan)
    app.mount("/mcp", mcp.streamable_http_app())

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report that the worker is up."""
        return {"status": "ok", "worker": worker}

    app.add_middleware(TraceMiddleware)
    return app
