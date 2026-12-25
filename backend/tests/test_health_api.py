"""Tests for GET /api/v1/health endpoint."""

from fastapi.testclient import TestClient


def test_health_endpoint_returns_200(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database_status"] == "ok"
    assert payload["service"] == "ai-performance-intelligence"
    assert "version" in payload
    assert "environment" in payload
    assert "timestamp" in payload
