---
name: add-a2a-delegation
description: Use when one research-assistant agent needs work done by another agent, when adding a worker to the supervisor, or when defining an A2A endpoint, agent card, or agent name.
disable-model-invocation: true
---

# Add A2A delegation

Implemented in milestone 4: `src/agents/workers/`. The SDK facts, version pin, and test pattern are in
the `a2a-sdk` skill; skills and their models are declared once in `workers/contracts/`; worker names
and URLs are in `AGENT_WORKER_URLS`. The steps below say it in general terms.

## Overview

Agents never import each other. Delegation goes through the supervisor or A2A. Agent names and A2A endpoints are defined once in `src/agents/`; agent cards are served at `/.well-known/agent-card.json`.

## Steps

1. Add the agent name and endpoint to the one module where agents are defined. Reference the constant elsewhere.
2. Declare the skill in `agents/workers/contracts/` (a `SkillSpec` with task and report models; agents never import `app.schema`). The host serves it over A2A and MCP.
3. The caller sends the task through `A2aPeers` (peers) or `RemoteMesh` (supervisor). It never imports the worker.
4. Pass the task a `Budget` (`budget.after(...)`); set the timeout from settings. A delegation that times out is a `WorkerError` that names the worker.
5. Trace the hop: one span on the caller, one on the worker, same trace ID.
6. Test in `src/tests/` with a mocked A2A client: the supervisor's routing and the timeout path.

## Rules

- Route through the supervisor when the choice depends on the question. Use direct A2A only for a fixed step.
- Send a structured task, not raw user text, when a task object is enough.
