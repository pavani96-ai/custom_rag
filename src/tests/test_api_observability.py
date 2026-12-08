"""Tests for the health endpoint, request IDs, and JSON log lines. No real services are called."""

import json

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider

from app.api.main import app
from app.observability import configure_logging
from app.observability.logs import add_trace_context, make_gcp_fields

client = TestClient(app)


def find_json_log(captured: str, event: str) -> dict:
    """Return the JSON log record with the given event name from stdout."""
    for line in captured.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if record.get("event") == event:
                return record
    raise AssertionError(f"no JSON log record for event {event!r}")


def test_health_returns_ok_and_echoes_request_id() -> None:
    """A valid client request ID is returned unchanged."""
    response = client.get("/health", headers={"x-request-id": "req-123"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"] == "req-123"


def test_generates_request_id_when_header_is_missing() -> None:
    """A missing request ID gets a generated 32-character value."""
    response = client.get("/health")
    assert len(response.headers["x-request-id"]) == 32


def test_replaces_overlong_request_id() -> None:
    """A request ID longer than 64 characters is not trusted."""
    response = client.get("/health", headers={"x-request-id": "x" * 65})
    assert len(response.headers["x-request-id"]) == 32


def test_request_log_is_json_with_request_id(capsys) -> None:  # type: ignore[no-untyped-def]
    """Each request writes one JSON line that carries the request ID."""
    configure_logging("INFO")
    client.get("/health", headers={"x-request-id": "abc"})
    record = find_json_log(capsys.readouterr().out, "request_completed")
    assert record["event"] == "request_completed"
    assert record["request_id"] == "abc"
    assert record["status_code"] == 200
    assert record["level"] == "info"


def test_replaces_request_id_with_unsafe_characters() -> None:
    """A request ID with spaces, quotes, or newlines is not echoed into logs or headers."""
    response = client.get("/health", headers={"x-request-id": 'bad "id" <x>'})
    replaced = response.headers["x-request-id"]
    # a fresh random hex ID; checking for "bad" was flaky, since b, a, and d are hex digits
    assert len(replaced) == 32
    assert all(char in "0123456789abcdef" for char in replaced)


def test_accepts_request_id_with_dashes_and_underscores() -> None:
    """Letters, digits, dashes, and underscores are safe request ID characters."""
    response = client.get("/health", headers={"x-request-id": "Req_42-abc"})
    assert response.headers["x-request-id"] == "Req_42-abc"


def test_log_line_inside_span_has_trace_and_span_ids() -> None:
    """A log line written inside a span carries that span's trace and span IDs."""
    provider = TracerProvider()
    with provider.get_tracer("test").start_as_current_span("work") as span:
        event = add_trace_context(None, "info", {"event": "inside"})
        context = span.get_span_context()
    assert event["trace_id"] == format(context.trace_id, "032x")
    assert event["span_id"] == format(context.span_id, "016x")


def test_log_line_outside_span_has_no_trace_ids() -> None:
    """Without an active span, no trace fields are added."""
    event = add_trace_context(None, "info", {"event": "outside"})
    assert "trace_id" not in event
    assert "span_id" not in event


def test_gcp_fields_link_trace_and_set_severity() -> None:
    """With a project set, the line gets Cloud Logging severity and trace fields."""
    processor = make_gcp_fields("demo-project")
    event = processor(None, "info", {"level": "warning", "trace_id": "abc"})
    assert event["severity"] == "WARNING"
    assert event["logging.googleapis.com/trace"] == "projects/demo-project/traces/abc"


def test_gcp_fields_skip_trace_link_without_project() -> None:
    """Without a project, severity is still set but no trace link is added."""
    processor = make_gcp_fields("")
    event = processor(None, "info", {"level": "info", "trace_id": "abc"})
    assert event["severity"] == "INFO"
    assert "logging.googleapis.com/trace" not in event


def test_request_span_adds_trace_id_to_request_log(capsys) -> None:  # type: ignore[no-untyped-def]
    """The request log line from the API middleware includes a trace ID."""
    configure_logging("INFO")
    client.get("/health", headers={"x-request-id": "traced"})
    record = find_json_log(capsys.readouterr().out, "request_completed")
    assert len(record["trace_id"]) == 32
    assert len(record["span_id"]) == 16


def test_request_that_raises_is_logged_as_500(capsys) -> None:  # type: ignore[no-untyped-def]
    """An unhandled error still writes one request log line, with status 500."""

    def boom() -> None:
        """Fail the way a bug in a route would."""
        raise RuntimeError("boom")

    configure_logging("INFO")
    app.add_api_route("/test-boom", boom)
    try:
        response = TestClient(app, raise_server_exceptions=False).get("/test-boom")
    finally:
        app.router.routes.pop()
    assert response.status_code == 500
    record = find_json_log(capsys.readouterr().out, "request_completed")
    assert record["status_code"] == 500
    assert record["path"] == "/test-boom"
