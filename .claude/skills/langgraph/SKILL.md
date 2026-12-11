---
name: langgraph
description: Use for any code that imports langgraph here (QueryMesh in src/agents/) - StateGraph, nodes, edges, conditional routing, Command, Send, reducers, checkpointers, interrupts, recursion limits, streaming, or graph tests. Applies the pinned version and repo rules, and checks the installed API before relying on it.
---

# LangGraph in this repo

LangGraph runs QueryMesh's agent orchestration (owner, 2026-12-09); LlamaIndex stays the RAG
engine. The agents reach the RAG over HTTP only. Read `.claude/skills/production-code/SKILL.md`
first; for adding a node or worker follow `add-agent-node`, which this skill backs with API facts.

## Pinned version and where it lives

- `src/requirements.txt` pins `langgraph==1.2.25` (runtime, test, and agents images; not on the
  host). Do not upgrade without `make check` and a CHANGELOG entry.
- `langgraph-checkpoint-postgres==3.3.0` is installed (owner approved a Postgres checkpointer, 2026-12-09; built 2026-12-11, see Checkpointer).

| What | Where |
|---|---|
| Graph build and `answer_question` | `src/agents/supervisor/graph.py` (`StateGraph`, `START`, `END`, `CompiledStateGraph`) |
| State | `src/agents/supervisor/state.py` (`MeshState` TypedDict; values are Pydantic models or primitives) |
| Node wrapper (caps, span, timing, step count) | `src/agents/middleware/node.py` (`guarded_node`) |
| Caps | `src/agents/middleware/limits.py` (`Limits`, `BudgetExceededError`) |
| HTTP retries | `src/agents/middleware/retry.py` (`send_with_retries`) |

## Check the installed API first

The host has no langgraph. Before using a class or argument this repo does not use yet:

```bash
docker compose --env-file .env -f ops/compose.yaml --profile agents run --rm --entrypoint python \
  agents -c "import inspect, langgraph.graph as g; print(inspect.signature(g.StateGraph.add_node))"
```

Then confirm with Context7 (`/websites/langchain_oss_python_langgraph`). If neither confirms it,
say so and leave it out.

## Building graphs

- **State:** `MeshState` is a `TypedDict`. Add fields on purpose, typed, with a comment;
  `NotRequired` for fields set later. No `dict[str, Any]` payloads in state.
- **Reducers:** a key written by parallel nodes (fan-out with `Send`, or two branches in one
  super-step) needs a reducer, e.g. `Annotated[list[Passage], operator.add]`. Without one,
  parallel writes raise `InvalidUpdateError`. A key with a reducer can no longer be reset by
  returning a new value; plan for that before adding one.
- **Nodes** take the state and return a partial update dict. Every node is wrapped in
  `guarded_node(name, limits)`; never add per-node cap or timing logic.
- **Routing:**
  - Fixed order: `add_edge`.
  - Choice from state: `add_conditional_edges(source, router_fn, path_map)`. Keep `router_fn` pure
    (reads state, returns a node name, no I/O, no model call), and give an explicit `path_map` or
    list so the graph renders and typos fail at compile time.
  - Update and route in one step: return `Command(update={...}, goto="node")`, annotated
    `-> Command[Literal["node_a", "node_b"]]`. Do not also `add_edge` from that node.
  - Fan-out: return `[Send("worker", {...}) for ...]` from a conditional edge; the worker gets only
    the `Send` payload; merge results through a reducer.
- **Loops** (grader → rewrite → retrieve) must end through state: a counter in state checked by
  the router (e.g. `rewrites < settings.agent_max_rewrites`, a setting to add in milestone 3 via
  `add-settings-field`; today only `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_CALLS`, and
  `AGENT_MAX_COST_USD` exist), plus the `Limits` caps. Also pass
  `{"recursion_limit": ...}` from settings as a backstop (top-level config key, not under
  `configurable`); the 1.x default is about 10,000 super-steps, far above our caps. Map
  `GraphRecursionError` to a limited answer the way `BudgetExceededError` is mapped now.
- **Errors:** `RetryPolicy` on `add_node` re-runs the whole node. Use it only for nodes whose side
  effects are safe to repeat, and never stack it on top of `send_with_retries` for the same call.
  HTTP 429/503 retries belong in `send_with_retries`. `error_handler=` on `add_node` (1.2+) can
  route a failed node to a fallback, but a RAG error is reported as an error, never replaced with a
  guessed answer (docs/architecture.md, "QueryMesh agents").
- **Async:** nodes are `async def`; run with `ainvoke` or `astream`. No blocking I/O in a node.

## Checkpointer and interrupts (milestone 3+)

- A checkpointer stores **run state** (where a run is in its loop) per `thread_id`. It is not
  chat memory: conversation history lives in the RAG (`conversation_id`; owner, 2026-12-09).
- Tests use `InMemorySaver` (`langgraph.checkpoint.memory`).
- `AsyncPostgresSaver` (`langgraph.checkpoint.postgres.aio`) is built in
  `agents/supervisor/checkpoints.py` as an accepted exception to "all SQL goes through `Db`", like
  the paper registry: the saver's tables live in schema `agents`, `setup()` runs on a login
  connection, and the saver runs on a pool whose connections `SET ROLE agents_rw` (migration 0016
  grants that role the saver's tables). `build_supervisor_graph(..., checkpointer=saver)`; the
  gateway passes one (`AGENT_CHECKPOINTS`), the CLI and evals pass none.
- `thread_id` is the conversation ID (a UUID the gateway issues or the caller sends back) or, with none, the question's trace ID; never free user text. A conversation's thread also holds its memory (`history`, `summary`): reset every other state field in the input of each question (`fresh_input`). Checkpoints
  hold questions and passages, so the scheduler deletes runs older than
  `AGENT_CHECKPOINT_TTL_DAYS` (hourly task `agents.purge_checkpoints`).
- `interrupt(payload)` pauses a node; resume with `Command(resume=value)` on the same `thread_id`.
  The node **restarts from the top** on resume, so code before `interrupt()` must be idempotent.
  Interrupts need a checkpointer.

## Observability and models

- Each node gets its `node.<name>` span from `guarded_node`; tool calls and RAG calls add their
  own spans. Every model call runs inside `llm_stage(...)` and adds its cost to `cost_usd` in state.
- Model output is validated with Pydantic before it enters state. Questions and passages are never
  logged.
- Do not use LangChain chat models or `create_react_agent` / prebuilt agents: models are Gemini on
  Vertex through the repo's provider layer, and tools go through MCP (`add-mcp-tool`).

## Testing

- Mock the RAG with `httpx.MockTransport` through `build_rag_client(settings, transport=...)`, as
  in `src/tests/test_agent_graph.py`. No real services.
- Test router functions directly with hand-built states (every branch, including the cap branch).
- Test the compiled graph end to end on a mocked RAG: final answer, spans in one trace, and the
  cap that stops it. Count RAG and model calls to prove loops end.
- Run `make check` before calling the work done.
