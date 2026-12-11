---
name: add-agent-node
description: Use when adding or changing a LangGraph node, worker agent, supervisor route, or graph state field for the research assistant (QueryMesh) in src/agents/.
---

# Add an agent node

## Overview

The research assistant is a LangGraph supervisor plus workers (discovery, ingestion, retrieval, grader, synthesizer) in `src/agents/`. The supervisor routes; each worker does one job. Workers never import each other: they delegate through the supervisor or A2A. Agents reach the RAG only through its HTTP API, using the typed RAG client in `src/agents/`. They never import `src/app/rag/`, `src/app/db/`, or `src/app/workers/`, and they build no retrieval of their own. Read `.claude/skills/production-code/SKILL.md` first, and `.claude/skills/langgraph/SKILL.md` for LangGraph API rules (routing, reducers, loops, checkpointer).

## Steps

1. Read the graph state `TypedDict`. Add a field on purpose, with a type and a comment. No untyped dicts between nodes.
2. Write the node as a small function that takes the state and returns a partial update. Keep logic in named helpers; no deep nesting.
3. Call tools through the MCP client (`add-mcp-tool`), and the RAG through its HTTP client. No tool logic in the node.
4. Run the node inside the shared agent middleware for step, tool-call, and cost caps. No per-agent cost or limit logic.
5. Wrap model calls in `llm_stage(...)`, cap output tokens from settings, and validate model output with a Pydantic model in `src/app/schema/models.py` before it goes into state.
6. Give the node a span (`add-observability`).
7. Register the node in the graph once. Agent names and A2A endpoints are defined in one place; reference the constant.
8. Test in `src/tests/` with a mocked model and mocked tools: the routing decision and the state update.

## Rules

- A node that needs another agent's output asks the supervisor or calls A2A (`add-a2a-delegation`).
- A RAG route the agents need but the API lacks is added to the API first (`src/app/api/routes.py`), then to the client, with a test on each side.
- The web app (`apps/web`, Research mode) calls the gateway, which calls the graph. No agent logic in interfaces.
- Changes to the loop, the grader, or prompts need `agent-eval` before merging.
