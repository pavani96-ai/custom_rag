"""The worker service: MCP tools, A2A skills and card, trace middleware, and the app."""

from agents.workers.transport.server.app import build_worker_app

__all__ = ["build_worker_app"]
