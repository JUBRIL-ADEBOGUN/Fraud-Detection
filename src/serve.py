"""FastAPI inference service loading an explicitly configured MLflow model."""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.features import XentePreprocessor  # noqa: F401 - required to deserialize the model

logger = logging.getLogger(__name__)


class XenteTransaction(BaseModel):
    """Raw transaction fields required by the trained preprocessing pipeline."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "TransactionId": "TransactionId_51888",
                "CustomerId": "CustomerId_1",
                "ProviderId": "ProviderId_4",
                "ProductId": "ProductId_10",
                "ProductCategory": "airtime",
                "ChannelId": "ChannelId_2",
                "Amount": -10000.0,
                "Value": 10000.0,
                "TransactionStartTime": "2025-01-21T16:49:14Z",
                "PricingStrategy": 4,
            }
        }
    )

    TransactionId: str = Field(min_length=1)
    CustomerId: str = Field(min_length=1)
    ProviderId: str = Field(min_length=1)
    ProductId: str = Field(min_length=1)
    ProductCategory: str = Field(min_length=1)
    ChannelId: str = Field(min_length=1)
    Amount: float
    Value: float = Field(ge=0)
    TransactionStartTime: datetime
    PricingStrategy: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_uri = None
    app.state.decision_threshold = 0.5
    model_uri = os.getenv("MLFLOW_MODEL_URI")
    if not model_uri:
        logger.error("MLFLOW_MODEL_URI is not configured; inference readiness will remain false")
    else:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        try:
            app.state.model = mlflow.sklearn.load_model(model_uri)
            app.state.model_uri = model_uri
            app.state.decision_threshold = float(
                getattr(app.state.model, "fraud_threshold_", 0.5)
            )
            logger.info("Loaded fraud model from %s", model_uri)
        except Exception:
            logger.exception("Could not load configured fraud model %s", model_uri)
    yield


app = FastAPI(title="Xente Fraud Detection API", version="2.0.0", lifespan=lifespan)
app.state.model = None
app.state.model_uri = None
app.state.decision_threshold = 0.5


@app.get("/health/live")
def liveness() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "live"}


@app.get("/health/ready")
def readiness(request: Request) -> dict[str, str]:
    """Report readiness only after the configured model has loaded."""
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready", "model_uri": request.app.state.model_uri}


@app.post("/predict")
def predict_fraud(transaction: XenteTransaction, request: Request) -> dict[str, Any]:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")

    row = pd.DataFrame([transaction.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    threshold = float(request.app.state.decision_threshold)
    return {
        "transaction_id": transaction.TransactionId,
        "product_category": transaction.ProductCategory,
        "fraudResult": bool(probability >= threshold),
        "fraud_probability": float(np.round(probability, 8)),
        "decision_threshold": threshold,
    }
