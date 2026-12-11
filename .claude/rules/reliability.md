# Reliability

- Set a timeout from settings on every external call (Vertex AI, Jina, Neo4j, Redis, arXiv, MCP, A2A).
- Retry only idempotent calls, and only for passing failures (429, 5xx, timeouts): doubling backoff with a cap on the wait and on the attempts. Use `src/app/utils/retry.py`; don't write a new retry loop.
- Handle HTTP 429 explicitly: honor `Retry-After` when present. After the cap, return a clear error (503), never a guessed answer.
- arXiv: at most one request every 3 seconds, for the API and PDF downloads alike.
- If Redis is down, serve the query uncached. Never fail a request because of the cache.
- Validate model and tool output with Pydantic before using it.
- Cap output tokens, agent steps, tool calls, and cost per question (settings, enforced by the shared agent middleware).
