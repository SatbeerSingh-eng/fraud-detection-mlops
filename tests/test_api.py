"""Unit tests for FastAPI endpoints using an isolated mock model."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, registry


class DummyFraudModel:
    """Lightweight mock classifier that flags transactions with V14 < -2.0 as high-risk."""

    def predict_proba(self, df):
        probs = np.where(df["V14"].values < -2.0, 0.92, 0.04)
        return np.column_stack([1.0 - probs, probs])


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Redirect production logs to temporary directory during tests
    monkeypatch.setattr("app.main.PRODUCTION_LOG_PATH", tmp_path / "test_logs.csv")
    monkeypatch.setattr("app.main.DATA_LOGS_DIR", tmp_path)

    registry.model = DummyFraudModel()
    registry.threshold = 0.5
    registry.metadata = {
        "model_type": "DummyFraudModel",
        "optimal_threshold": 0.5,
        "metrics": {"pr_auc": 0.95},
    }
    return TestClient(app)


def _sample_tx(v14: float = 0.0, amount: float = 75.0) -> dict:
    tx = {f"V{i}": 0.0 for i in range(1, 29)}
    tx["V14"] = v14
    tx["Amount"] = amount
    return tx


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_legitimate_transaction(client):
    resp = client.post("/predict", json=_sample_tx(v14=0.2, amount=50.0))
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fraud"] is False
    assert body["risk_tier"] == "LOW"
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_fraudulent_transaction(client):
    resp = client.post("/predict", json=_sample_tx(v14=-4.5, amount=850.0))
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fraud"] is True
    assert body["risk_tier"] == "HIGH"
    assert body["fraud_probability"] > 0.5


def test_predict_batch_endpoint(client):
    payload = {
        "transactions": [
            _sample_tx(v14=0.1, amount=20.0),
            _sample_tx(v14=-3.5, amount=420.0),
            _sample_tx(v14=-5.0, amount=999.0),
        ]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_transactions"] == 3
    assert body["flagged_fraud_count"] == 2
    assert len(body["predictions"]) == 3


def test_predict_validation_error_on_negative_amount(client):
    resp = client.post("/predict", json=_sample_tx(amount=-15.0))
    assert resp.status_code == 422
