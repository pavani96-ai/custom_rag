---
name: add-observability
description: Use when adding logging, tracing, metrics, or model cost reporting to an agent node, tool call, Celery task, client call, or health endpoint, or when code uses print or the stdlib logger.
disable-model-invocation: true
---

# Add observability

## Overview

Logs are structlog JSON through `src/app/observability/logs.py`; traces and metrics are OpenTelemetry (`tracing.py`, `metrics.py`). Every model call reports tokens and cost. See `.claude/rules/observability.md`.

## Steps

1. Get the logger with `logger = get_logger(__name__)` (`from app.observability import get_logger`; never `import structlog`; it sets logging up on first use, so call no `configure_logging`) and bind request or job IDs with `start_log_context`. Never `print` or `logging.getLogger`, and never wrap a logger call in a helper.
2. Wrap a new node, tool call, or task in a span with a clear name, such as `agent.grade` or `tool.search_arxiv`.
3. Run every model call inside `llm_stage("<stage>")` so it logs `llm_usage` with tokens and cost.
4. Time pipeline stages with `record_stage`; count outcomes with the existing `record_*` helpers before adding a new instrument.
5. On a cache hit, set `cache.hit=true` on the span. Cache hits still get a span.
6. A new service exposes `/health`.

## Never log

- Prompts, questions, passages, or model output (Langfuse, when enabled, is the one exception)
- Keys, tokens, passwords, or full auth headers
- Personal data (`.claude/rules/data-privacy.md`)

## Test

In `src/tests/`, assert the span exists and the log line is JSON with the trace ID, using an in-memory span exporter.
