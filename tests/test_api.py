"""Tests for the FastAPI inference gateway."""

from fastapi.testclient import TestClient

from api.server import app


def test_fastapi_health_and_infer():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    data_h = r_health.json()
    assert data_h["status"] == "ok"
    assert data_h["kb_docs"] >= 24

    r_inf = client.post(
        "/v1/infer",
        json={
            "query": "I bought an annual Growth plan 10 days ago and used 150,000 tokens. Am I eligible for a refund?",
            "profile": "mock",
            "router_mode": "logreg",
        },
    )
    assert r_inf.status_code == 200
    body = r_inf.json()
    assert body["tier"] >= 2
    assert "not eligible" in body["final_answer"].lower() or "eligible=false" in body["final_answer"].lower()
