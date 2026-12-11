"""Tests for browser CORS rules. The web UI runs on another origin than the API."""

from fastapi.testclient import TestClient

from app.api.main import app
from app.config.settings import get_settings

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


def test_preflight_allows_put_from_the_web_origin() -> None:
    """The research toggle is a PUT; the browser's preflight for it must be accepted."""
    origin = get_settings().web_origins.split(",")[0].strip()
    response = TestClient(app).options(
        "/collections/x/research",
        headers={"origin": origin, "access-control-request-method": "PUT"},
    )
    assert response.status_code == 200
    assert "PUT" in response.headers["access-control-allow-methods"]
