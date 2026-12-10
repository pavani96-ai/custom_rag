# Observability

- `configure_logging` in `src/app/observability/logs.py` sets logging up once at startup; modules log with `logger = structlog.get_logger(__name__)` and bind request or job IDs with `start_log_context` (owner, 2026-12-09: no `get_logger` wrapper). Never use bare `print` or the stdlib `logging` calls, and never wrap one logger call in a helper function: call `logger.info`, `logger.warning`, or `logger.error` where the event happens.
- Every log line carries the OpenTelemetry trace ID (added by `logs.py`). Bind request or job IDs with `start_log_context`.
- New agent nodes, tool calls, and Celery tasks get an OpenTelemetry span; time pipeline stages with `record_stage`.
- Every model call runs inside `llm_stage(...)` so it logs `llm_usage` (stage, tokens, cost); per-request totals come from those events (`observability/metrics.py`).
- Cached responses are marked on the span (for example `cache.hit=true`). Cache hits still get traced.
- Never log secrets or full auth headers. Logs carry IDs, counts, durations, statuses, and error types, never prompts, user text, or passages. Langfuse tracing is the one exception: it is opt-in and carries raw text (owner's decision, see CHANGELOG.md).
- Services expose `/health`. A new service adds a readiness check when it has dependencies to wait for.
