---
name: add-mcp-tool
description: Use when adding or changing a tool that agents call (search, ask, arXiv lookup, ingestion status), or when code is about to put tool logic inside an agent node.
disable-model-invocation: true
---

# Add an MCP tool

## Overview

Agent tools go through the MCP server in `src/app/mcp/` (`server.py` over the typed API client `client.py`), served over streamable HTTP by the `mcp` Compose service. No tool logic inside agent nodes. Check current FastMCP docs with Context7 before writing the code.

## Two servers

- Tools for people's MCP clients (list, search, ask, ingest a file) go in `src/app/mcp/server.py`.
- Tools the QueryMesh supervisor calls are worker **skills**: declared once in
  `src/agents/workers/contracts/` and served as MCP tools by `agents/workers/transport/server/` (see the
  `fastmcp` skill). Do not put a tool in an agent node, and do not start a third server.

## Steps (for `src/app/mcp`)

1. Add the tool to `src/app/mcp/server.py`. Start a new server only for a new domain, and say why first.
2. Define input and output as Pydantic models in `src/app/schema/models.py`. Validate input at the boundary; keep the output small.
3. Write the tool as a plain function. Its docstring is what the agent reads, so make it precise.
4. Give every call a timeout from settings; retries follow `.claude/rules/reliability.md`.
5. Give the call a span (`add-observability`). Don't log query text.
6. The agent calls the tool through the MCP client, never by importing the server module.
7. Test in `src/tests/` with the backing call mocked: valid input, input Pydantic rejects, and the timeout.

## Rules

- Search and SQL calls are parameterized (`postgres-query`). Never build a query from user text.
- Cap result counts in the tool, not in the agent.
- The MCP server checks the `Host` header and has no sign-in of its own: it stays on the local network.
