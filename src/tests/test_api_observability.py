"""Tests for the health endpoint, request IDs, and JSON log lines. No real services are called."""

import json

from fastapi.testclient import TestClient

from app.api.main import app
from app.observability import configure_logging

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
