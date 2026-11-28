"""Unit tests for the mock session API (Unit 1, Session 3)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from novacart.api_server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_sessions(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["sessions"] > 0


def test_sessions_endpoint_paginates(client):
    response = client.get("/api/v1/sessions", params={"limit": 5, "offset": 0})
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] > 5
    assert len(payload["data"]) == 5
    assert payload["limit"] == 5

    page_two = client.get("/api/v1/sessions", params={"limit": 5, "offset": 5}).json()
    assert page_two["data"][0] != payload["data"][0]


def test_session_payload_is_nested_json(client):
    session = client.get("/api/v1/sessions", params={"limit": 1}).json()["data"][0]
    assert isinstance(session["customer"], dict)
    assert "customer_id" in session["customer"]
    assert isinstance(session["events"], list)


def test_customer_sessions_and_missing_customer(client):
    session = client.get("/api/v1/sessions", params={"limit": 1}).json()["data"][0]
    customer_id = session["customer"]["customer_id"]

    response = client.get(f"/api/v1/customers/{customer_id}/sessions")
    assert response.status_code == 200
    assert response.json()["count"] >= 1

    missing = client.get("/api/v1/customers/does-not-exist/sessions")
    assert missing.status_code == 404
