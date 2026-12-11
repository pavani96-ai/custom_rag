# Observability

- `get_logger` in `src/app/observability/logs.py` is the one logging helper: modules log with `logger = get_logger(__name__)` (from `app.observability`; never import `structlog` in a module). The first call sets logging up from settings (`LOG_LEVEL`, `GOOGLE_CLOUD_PROJECT`, `LOG_STREAM`), so entry points do not configure it; the command-line tools run with `LOG_STREAM=stderr` to keep stdout for their JSON. Bind request or job IDs with `start_log_context` (owner, 2026-12-11: one helper replaces the 2026-12-09 rule of `structlog.get_logger(__name__)` plus `configure_logging(...)` at each entry point). Never use bare `print` or the stdlib `logging` calls, and never wrap one logger call in a helper function: call `logger.info`, `logger.warning`, or `logger.error` where the event happens.
- Every log line carries the OpenTelemetry trace ID (added by `logs.py`). Bind request or job IDs with `start_log_context`.
- New agent nodes, tool calls, and Celery tasks get an OpenTelemetry span; time pipeline stages with `record_stage`.
- Every model call runs inside `llm_stage(...)` so it logs `llm_usage` (stage, tokens, cost); per-request totals come from those events (`observability/metrics.py`).
- Cached responses are marked on the span (for example `cache.hit=true`). Cache hits still get traced.
- API request log lines carry `user_id` (the opaque UUID, never the email or name; owner, 2026-12-11).
- Never log secrets or full auth headers. Logs carry IDs, counts, durations, statuses, and error types, never prompts, user text, or passages. Langfuse tracing is the one exception: it is opt-in and carries raw text (owner's decision, see CHANGELOG.md).
- Services expose `/health`. A new service adds a readiness check when it has dependencies to wait for.
