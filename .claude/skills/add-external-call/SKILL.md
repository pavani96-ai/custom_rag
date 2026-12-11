---
name: add-external-call
description: Use when writing code that calls an external service (Vertex AI, Jina, Neo4j, Redis, arXiv, an MCP server, an A2A agent, or any HTTP API), or when handling 429 responses, retries, or timeouts.
disable-model-invocation: true
---

# Add an external call

## Overview

Every external call has a timeout, explicit 429 handling, and validated output. Retries are only for idempotent calls, with doubling backoff and a cap. See `.claude/rules/reliability.md`.

## Steps

1. Put the client with its kind: model and embedding clients in `src/app/rag/providers/`, storage in `src/app/rag/storage/`, agent-side clients (the RAG HTTP client, arXiv, A2A) in `src/agents/`. Callers get the client; they don't build it.
2. Set the timeout from settings. No call goes out without one.
3. Decide whether the call is idempotent. Reads and searches are. Model generation, and writes the service doesn't dedupe, are not retried blindly.
4. Retry passing failures with `src/app/utils/retry.py` (429, 5xx, timeouts). Don't write a new retry loop.
5. Handle 429: honor `Retry-After` when present; after the cap, return a clear error (503). Never loop.
6. Validate the response with a Pydantic model (`src/app/schema/models.py`) before using any field.
7. Redis down means serve uncached (`cache-query`). Never fail a request because of the cache.
8. Log the error type and status code with `record_provider_error` / `record_provider_retry`. Don't log request bodies, prompts, or auth headers.

## Test

In `src/tests/`, mock the client: success, timeout, 429 then success, the retry cap, and a response Pydantic rejects.
