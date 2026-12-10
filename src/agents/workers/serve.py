"""Run one worker as a service: `python -m agents.workers.serve <name>`.

Listens on the port in the worker's URL (`AGENT_WORKER_URLS`): MCP tools at `/mcp/`, the A2A
endpoint and card, and `/health`. One image runs all five workers; Compose starts one service per
name. Logs go to stdout; spans join the caller's trace.
"""

import argparse
import asyncio
import sys

import structlog
import uvicorn

from agents.workers.directory import WORKER_NAMES, worker_port
from agents.workers.transport.server import build_worker_app
from agents.workers.wiring import build_worker
from app.config.settings import Settings, get_settings
from app.observability.logs import configure_logging
from app.observability.metrics import install_usage_logging
from app.observability.tracing import configure_tracing

logger = structlog.get_logger(__name__)


async def serve(name: str, settings: Settings) -> None:
    """Build the worker and serve it until the process is stopped; then close its clients."""
    skills, closers = build_worker(name, settings)
    app = build_worker_app(name, skills, settings)
    config = uvicorn.Config(
        app, host="0.0.0.0", port=worker_port(settings, name), log_level="warning"
    )
    logger.info("worker_started", worker=name, port=config.port)
    try:
        await uvicorn.Server(config).serve()
    finally:
        for close in closers:
            await close()


def main(argv: list[str] | None = None) -> int:
    """Parse the worker name and serve it."""
    parser = argparse.ArgumentParser(description="Run one QueryMesh worker service.")
    parser.add_argument("name", choices=WORKER_NAMES)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_tracing(f"agents-{args.name}-worker")
    install_usage_logging()
    asyncio.run(serve(args.name, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
