---
name: a2a-sdk
description: Use for any code that imports a2a (QueryMesh workers in src/agents/workers/) - an A2A agent card, an AgentExecutor, a peer call from one worker to another, trace and budget propagation, or a test of a delegation. Applies the pinned SDK version and what was checked against it.
disable-model-invocation: true
---

# A2A in this repo

A2A (Agent2Agent) carries **peer delegation** between QueryMesh workers: the grader asks Discovery
for papers, Discovery asks Ingestion to queue them, with no supervisor in between. The supervisor
reaches workers over MCP instead (`fastmcp` skill). Read `add-a2a-delegation` for the rules and
`production-code` first.

## Pinned version

- `src/requirements-agents.txt` pins `a2a-sdk[http-server]==0.3.26` (A2A protocol 0.3), installed in
  the agents and test images only. **Do not move to 1.x on its own:** 1.x needs starlette 1.x, and
  the API's fastapi 0.115.6 needs starlette < 0.42. Its API also differs (protobuf messages,
  `create_jsonrpc_routes`, `SendMessage`). Upgrading means fastapi first, a CHANGELOG entry, and
  `make check`.
- Context7 has two sets of docs: `/a2aproject/a2a-python` is 1.x-shaped. For 0.3, read the source
  in the image: `docker run --rm --entrypoint python rag-agents:local -c "import a2a, inspect; ..."`.

## Where it lives

| What | Where |
|---|---|
| Worker names, URLs (one registry) | `agents/workers/directory.py`, `AGENT_WORKER_URLS` |
| Every skill: worker, name, task and report models | `agents/workers/contracts/` (`SkillSpec`) |
| A2A server: executor, card, app | `agents/workers/transport/server/` (`SkillExecutor`, `agent_card`, `build_worker_app`) |
| A2A client (`A2aPeers`) | `agents/workers/transport/` (`mcp_client.py`, `a2a_client.py`) |
| Who delegates to whom | `services/grader.py` (to Discovery), `services/discovery.py` (to Ingestion) |

## The 0.3.26 API as used here (checked)

- **Server:** `A2AFastAPIApplication(agent_card=card, http_handler=DefaultRequestHandler(agent_executor=ex, task_store=InMemoryTaskStore())).build(**fastapi_kwargs)` returns a FastAPI app with the card at `/.well-known/agent-card.json` and JSON-RPC at `/`. Mount other things (MCP at `/mcp`, `/health`) on that app.
- **Executor:** `async execute(context, event_queue)`; `TaskUpdater(event_queue, context.task_id, context.context_id)`, then `add_artifact([Part(root=DataPart(data=...))], name=...)` and `complete()`, or `failed(message)`. `cancel` may raise `NotImplementedError` for one-shot skills.
- **Task shape:** one `DataPart` `{"skill": name, "task": {...}}`; the result is one `DataPart` artifact holding the report (`report.model_dump(mode="json")`). Structured tasks, never raw user text.
- **Client:** `A2ACardResolver(http, base_url).get_agent_card()`, `ClientFactory(ClientConfig(httpx_client=http, streaming=False)).create(card)`, then `async for event in client.send_message(Message(...), context=ClientCallContext(state={"http_kwargs": {"headers": {...}}}))`. A non-streaming event is a `(Task, update)` tuple; read `task.artifacts`. The card's `url` is where the RPC goes, so it must be the worker's real address.
- **Errors:** the client raises `A2AClientError` subclasses (`A2AClientHTTPError`, `A2AClientTimeoutError`), not httpx errors. `A2aPeers` maps them to `WorkerError` with a fixed text that names the worker.

## Rules that follow

- Declare a new skill once in `contracts/` (task and report models, both `extra="forbid"`; every report field has a default so a failure can build a report with only `error`). A handler raises; `serve_skill` turns it into `report.error` and the caller raises the same exception again.
- A task carries the caller's `Budget` (tool calls and cost left). A delegating worker passes `budget.after(...)` on and adds the callee's `tool_calls_used` and `cost_usd` to its own report. A worker with no budget refuses (`ensure_budget`).
- Trace context goes in the HTTP `traceparent` header (`mesh.trace_headers()`), and `TraceMiddleware` joins it. The SDK adds its own spans between ours, so a test asserts the worker span **descends from** the `a2a.send.*` span, not that it is the direct child.
- A failed delegation must not lose work already paid for: the grader keeps its grade and sets `peer_error`. Budget errors always propagate.
- Timeouts come from settings (`AGENT_PEER_TIMEOUT_SECONDS`, connect `AGENT_WORKER_CONNECT_TIMEOUT_SECONDS`). A peer that could not be connected to is retried (`AGENT_WORKER_MAX_ATTEMPTS`, backoff `AGENT_WORKER_BACKOFF_*`; `WorkerUnreachableError`); a timeout after connecting is never retried: a delegation may already have queued papers.
- A worker has no sign-in; it is reachable only on the Compose or cluster network (per-agent service tokens are milestone 7).

## Testing

Run the real worker apps in process behind `HostRouter` (`tests/test_agent_workers.py`): it routes
each worker's URL to its ASGI app, so MCP and A2A framing, headers, and spans are real, with a mocked
RAG, scripted models, and a fake arXiv and registry. Start each app's lifespan
(`app.router.lifespan_context(app)`), or the MCP session manager is not running. Cover: the card, a
delegation, a peer that is down, an unknown skill, no budget, and one question's spans in one trace.
