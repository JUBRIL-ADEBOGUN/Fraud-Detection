import numpy as np
from fastapi.testclient import TestClient

from src import serve


class _FakeModel:
    fraud_threshold_ = 0.4

    def predict_proba(self, _frame):
        return np.array([[0.7, 0.3]])


def test_api_health_and_prediction_use_loaded_model_threshold(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_URI", "models:/fraud-detection-model/7")
    monkeypatch.setattr(serve.mlflow.sklearn, "load_model", lambda _uri: _FakeModel())
    transaction = {
        "TransactionId": "transaction-1",
        "CustomerId": "customer-1",
        "ProviderId": "provider-1",
        "ProductId": "product-1",
        "ProductCategory": "airtime",
        "ChannelId": "channel-1",
        "Amount": 100.0,
        "Value": 100.0,
        "TransactionStartTime": "2025-01-21T16:49:14Z",
        "PricingStrategy": 4,
    }

    with TestClient(serve.app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        response = client.post("/predict", json=transaction)

    assert response.status_code == 200
    assert response.json()["fraudResult"] is False
    assert response.json()["decision_threshold"] == 0.4


def test_api_not_ready_without_model(monkeypatch):
    monkeypatch.delenv("MLFLOW_MODEL_URI", raising=False)
    with TestClient(serve.app) as client:
        assert client.get("/health/ready").status_code == 503
