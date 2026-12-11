---
name: fastmcp
description: Use for any code that imports mcp (FastMCP servers or MCP clients) here - a worker's tools in src/agents/workers/, the RAG MCP server in src/app/mcp/, a new tool, the supervisor's call to a worker, or a test of either. Applies the pinned SDK and what was checked against it.
disable-model-invocation: true
---

# FastMCP in this repo

Two MCP servers exist, both on the official SDK's FastMCP (`from mcp.server.fastmcp import FastMCP`):
`src/app/mcp/` (the RAG's tools for people's MCP clients; see `add-mcp-tool`) and the QueryMesh
workers (`src/agents/workers/transport/server/`), which the supervisor calls. Peer delegation between workers
is A2A, not MCP (`a2a-sdk` skill). Read `production-code` first.

## Pinned version

- `mcp==1.27.2` (`src/requirements-mcp.txt`, and `requirements-agents.txt` for the agents image).
  **Not the standalone `fastmcp` package:** 4.x conflicts with fastapi 0.115.6. Check the installed
  API in the image before using something this repo does not use yet.

## Worker servers (`agents/workers/transport/server/`)

- Built as `FastMCP(name, stateless_http=True, json_response=True, streamable_http_path="/", transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts(settings)))`. Stateless JSON means any replica answers any call; the Host header must be one of the workers' addresses (the registry in settings).
- Mounted on the A2A FastAPI app: `app.mount("/mcp", mcp.streamable_http_app())`, and the app's lifespan must run `mcp.session_manager.run()` (without it every call fails: the task group is not initialized). The URL is `<worker>/mcp/` with the trailing slash.
- One tool per skill, added with `mcp.add_tool(fn, name=..., description=..., annotations=...)`. The function takes one parameter `task` annotated with the skill's task model and returns its report model; FastMCP builds the input schema (`{"task": {...}}`) and the output schema from those annotations, and the call result carries the report in `structuredContent`. Setting `fn.__annotations__` on a closure is how one generic function serves every skill.
- A tool never raises for a domain failure: the report's `error` carries it (`serve_skill`), and `RemoteMesh` raises the same exception on the caller's side. A tool error (`isError`) means the framework refused the call.
- A contextvar set by a pure ASGI middleware reaches the tool in stateless mode (checked); `TraceMiddleware` uses this for the caller's `traceparent` and bearer token. Use a pure ASGI middleware, not `BaseHTTPMiddleware`.

## Calling a worker (`agents/workers/transport/` (`mcp_client.py`, `a2a_client.py`), `RemoteMesh`)

- Use `streamable_http_client(url, http_client=client)`; `streamablehttp_client` is deprecated and asserts when it is given an `httpx.Timeout`. Build the `httpx.AsyncClient` yourself (headers, timeout from settings, optional test transport) and close it.
- `ClientSession(read, write, read_timeout_seconds=timedelta(...))`, `await session.initialize()`, `await session.call_tool(name, {"task": task.model_dump(mode="json")})`, then validate `structuredContent` with the report model. A session per call is cheap on a stateless server.
- Timeouts come from settings (`AGENT_WORKER_TIMEOUT_SECONDS`, connect `AGENT_WORKER_CONNECT_TIMEOUT_SECONDS`). A call that could not connect (worker down or restarting) is retried with backoff (`AGENT_WORKER_MAX_ATTEMPTS` 3, `AGENT_WORKER_BACKOFF_INITIAL_SECONDS` 1, `_MAX_SECONDS` 8; `WorkerUnreachableError`, `retry_unreached`); a call that reached the worker and timed out is not, since a model call is not free to repeat, and the RAG client retries its own calls. A connection or timeout failure becomes `WorkerError` naming the worker (the SDK raises `ExceptionGroup` and `McpError` as well as httpx errors; catch them all).
- The signed-in user's token travels as `Authorization: Bearer` (`current_user_token()`), so the retrieval worker calls the RAG as that user. Never put it in a task or report.

## Testing

Run the worker apps in process (`HostRouter` in `tests/test_agent_workers.py`) and call them through `RemoteMesh(settings, transport=router)`. Test valid input, input Pydantic rejects, no budget, the worker down, a RAG error with its status, and the token reaching the RAG.
