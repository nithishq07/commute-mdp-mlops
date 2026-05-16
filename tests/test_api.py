"""
Tests for FastAPI inference endpoints.

Uses httpx TestClient (ASGI transport) to test all endpoints.

Run with: pytest tests/test_api.py -v
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api import app


@pytest.fixture(scope="module")
def client():
    """Create TestClient with lifespan (runs startup event)."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Health endpoint
# ---------------------------------------------------------------------------

def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "version" in data


# ---------------------------------------------------------------------------
# 2. Predict LNL → Bike
# ---------------------------------------------------------------------------

def test_predict_lnl(client):
    resp = client.post(
        "/predict",
        json={"traffic": "Low", "climate": "Normal", "waiting": "Low"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"] == "LNL"
    assert data["recommended_mode"] == "Bike", (
        f"Expected 'Bike' for LNL, got '{data['recommended_mode']}'"
    )
    assert "q_values" in data
    assert "v_star" in data
    assert "explanation" in data


# ---------------------------------------------------------------------------
# 3. Predict HNL → Metro
# ---------------------------------------------------------------------------

def test_predict_hnl(client):
    resp = client.post(
        "/predict",
        json={"traffic": "High", "climate": "Normal", "waiting": "Low"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"] == "HNL"
    assert data["recommended_mode"] == "Metro", (
        f"Expected 'Metro' for HNL, got '{data['recommended_mode']}'"
    )


# ---------------------------------------------------------------------------
# 4. Invalid traffic → 422
# ---------------------------------------------------------------------------

def test_predict_invalid_traffic(client):
    resp = client.post(
        "/predict",
        json={"traffic": "Bad", "climate": "Normal", "waiting": "Low"},
    )
    assert resp.status_code == 422, (
        f"Expected 422 for invalid traffic, got {resp.status_code}"
    )


# ---------------------------------------------------------------------------
# 5. GET /policy returns 12 entries
# ---------------------------------------------------------------------------

def test_get_policy_all_states(client):
    resp = client.get("/policy")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 12, f"Expected 12 policy entries, got {len(data)}"
    # Verify each entry has required fields
    for entry in data:
        assert "state" in entry
        assert "recommended_mode" in entry
        assert "v_star" in entry


# ---------------------------------------------------------------------------
# 6. Simulate trajectory correct length
# ---------------------------------------------------------------------------

def test_simulate_trajectory(client):
    steps = 7
    resp = client.post(
        "/simulate",
        json={"state": "HNL", "steps": steps},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "trajectory" in data
    assert len(data["trajectory"]) == steps, (
        f"Expected trajectory of length {steps}, got {len(data['trajectory'])}"
    )
    assert "total_reward" in data
    assert "modes_used" in data
    # Total reward should be negative (cost function)
    assert data["total_reward"] < 0
