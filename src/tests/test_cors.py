"""Tests for browser CORS rules. The web UI runs on another origin than the API."""

from fastapi.testclient import TestClient

from app.api.main import app

PREFLIGHT_REJECTS_UNKNOWN_ORIGIN_CASES = ["https://evil.example", "http://attacker.local:3000"]


def test_preflight_rejects_unknown_origin() -> None:
    """Origins outside the configured list get no allow header."""
    for origin in PREFLIGHT_REJECTS_UNKNOWN_ORIGIN_CASES:
        client = TestClient(app)
        response = client.options(
            "/health",
            headers={"origin": origin, "access-control-request-method": "GET"},
        )
        assert "access-control-allow-origin" not in response.headers
