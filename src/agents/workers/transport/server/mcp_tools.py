"""Serve a skill as an MCP tool whose input and output schemas are its task and report."""

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from agents.workers.runtime import BoundSkill, serve_skill

# Tools may call out and cost money; none changes anything the user owns, except queue_papers.
TOOL_HINTS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)


def register_tool(mcp: FastMCP, bound: BoundSkill) -> None:
    """Add one skill as an MCP tool whose input and output schemas are its task and report."""
    spec = bound.spec

    async def tool(task: Any) -> Any:
        """Run the skill; a failure comes back inside the report."""
        return await serve_skill(bound, task, "mcp")

    tool.__annotations__ = {"task": spec.task, "return": spec.report}
    mcp.add_tool(tool, name=spec.name, description=spec.description, annotations=TOOL_HINTS)
