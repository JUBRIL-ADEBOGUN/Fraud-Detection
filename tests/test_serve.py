import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import serve
from src.features import XentePreprocessor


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


def test_api_loads_and_serves_a_real_saved_mlflow_model(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "TransactionId": ["transaction-1", "transaction-2", "transaction-3", "transaction-4"],
            "CustomerId": ["customer-1", "customer-1", "customer-2", "customer-2"],
            "ProviderId": ["provider-1", "provider-1", "provider-2", "provider-2"],
            "ProductId": ["product-1", "product-1", "product-2", "product-2"],
            "ProductCategory": ["airtime", "airtime", "finance", "finance"],
            "ChannelId": ["channel-1", "channel-1", "channel-2", "channel-2"],
            "Amount": [100.0, -50.0, 250.0, -500.0],
            "Value": [100.0, 50.0, 250.0, 500.0],
            "TransactionStartTime": [
                "2025-01-21T16:49:14Z",
                "2025-01-21T16:50:14Z",
                "2025-01-22T16:49:14Z",
                "2025-01-22T16:50:14Z",
            ],
            "PricingStrategy": [4, 4, 2, 2],
        }
    )
    labels = np.array([0, 0, 1, 1], dtype="int8")
    preprocessor = XentePreprocessor()
    features = preprocessor.fit_transform(frame, labels)
    categorical_columns = ["ProviderId", "ProductId", "ProductCategory", "ChannelId"]
    numeric_columns = [column for column in features.columns if column not in categorical_columns]
    classifier = Pipeline(
        [
            (
                "encode",
                ColumnTransformer(
                    [
                        (
                            "category",
                            OneHotEncoder(handle_unknown="ignore"),
                            categorical_columns,
                        ),
                        ("numeric", "passthrough", numeric_columns),
                    ]
                ),
            ),
            ("logistic", LogisticRegression(random_state=42)),
        ]
    )
    classifier.fit(features, labels)
    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("classifier", classifier)]
    )
    pipeline.fraud_threshold_ = 0.35
    model_path = tmp_path / "fraud_model"
    mlflow.sklearn.save_model(pipeline, path=str(model_path))

    monkeypatch.setenv("MLFLOW_MODEL_URI", str(model_path))
    transaction = frame.iloc[[-1]].drop(columns=[]).iloc[0].to_dict()
    transaction["TransactionStartTime"] = "2025-01-23T16:50:14Z"

    with TestClient(serve.app) as client:
        ready = client.get("/health/ready")
        response = client.post("/predict", json=transaction)

    assert ready.status_code == 200
    assert response.status_code == 200
    assert response.json()["decision_threshold"] == 0.35
