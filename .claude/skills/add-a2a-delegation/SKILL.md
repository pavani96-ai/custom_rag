---
name: add-a2a-delegation
description: Use when one research-assistant agent needs work done by another agent, when adding a worker to the supervisor, or when defining an A2A endpoint, agent card, or agent name.
---

# Add A2A delegation

## Overview

Agents never import each other. Delegation goes through the supervisor or A2A. Agent names and A2A endpoints are defined once in `src/agents/`; agent cards are served at `/.well-known/agent-card.json`.

## Steps

1. Add the agent name and endpoint to the one module where agents are defined. Reference the constant elsewhere.
2. Expose the worker as an A2A endpoint with input and output Pydantic models in `src/app/schema/models.py`.
3. The caller sends the task through the A2A client. It never imports the worker's graph.
4. Set a timeout and a step cap from settings. A delegation that times out returns a clear error to the supervisor.
5. Trace the hop: one span on the caller, one on the worker, same trace ID.
6. Test in `src/tests/` with a mocked A2A client: the supervisor's routing and the timeout path.

## Rules

- Route through the supervisor when the choice depends on the question. Use direct A2A only for a fixed step.
- Send a structured task, not raw user text, when a task object is enough.
