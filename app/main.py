"""FastAPI inference service for real-time credit card fraud detection."""

from __future__ import annotations

import csv
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException

from app.schemas import (
    BatchPredictionResponse,
    BatchTransactionRequest,
    HealthResponse,
    PredictionResponse,
    TransactionRequest,
)
from src.config import (
    DATA_LOGS_DIR,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    PRODUCTION_LOG_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class ModelRegistry:
    """In-memory holder for the active fraud model and threshold metadata."""

    def __init__(self) -> None:
        self.model: Any = None
        self.threshold: float = 0.5
        self.metadata: dict = {}

    def load(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> None:
        if not model_path.exists():
            logger.warning("Model artifact not found at %s. API running in uninitialized state.", model_path)
            return

        clf = xgb.XGBClassifier()
        clf.load_model(model_path)
        self.model = clf

        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.threshold = float(self.metadata.get("optimal_threshold", 0.5))
        logger.info("Loaded model from %s (threshold=%.4f)", model_path, self.threshold)


registry = ModelRegistry()


def classify_risk_tier(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "HIGH"
    if probability >= threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def log_predictions(df: pd.DataFrame, probs: list[float], preds: list[bool], log_path: Path = PRODUCTION_LOG_PATH) -> None:
    """Append scored transactions to CSV for post-deployment Evidently AI drift checks."""
    DATA_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()

    now_iso = datetime.now(timezone.utc).isoformat()
    fieldnames = ["timestamp_utc"] + FEATURE_COLUMNS + ["fraud_probability", "is_fraud"]

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for idx, row in df.iterrows():
            record = {"timestamp_utc": now_iso}
            for col in FEATURE_COLUMNS:
                record[col] = row[col]
            record["fraud_probability"] = round(float(probs[idx]), 6)
            record["is_fraud"] = int(preds[idx])
            writer.writerow(record)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="Real-Time Financial Fraud Detection API",
    description="Production-ready XGBoost fraud scoring service with request logging for drift monitoring.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok" if registry.model is not None else "model_not_loaded",
        model_loaded=registry.model is not None,
        threshold=registry.threshold if registry.model is not None else None,
    )


@app.get("/model/info", tags=["System"])
def model_info() -> dict:
    if registry.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    return registry.metadata


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_transaction(payload: TransactionRequest) -> PredictionResponse:
    if registry.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train` first.")

    start = time.perf_counter()
    row_dict = payload.model_dump()
    df = pd.DataFrame([row_dict])[FEATURE_COLUMNS]

    prob = float(registry.model.predict_proba(df)[0, 1])
    is_fraud = bool(prob >= registry.threshold)
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    log_predictions(df, [prob], [is_fraud])

    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=round(prob, 6),
        threshold_used=round(registry.threshold, 6),
        risk_tier=classify_risk_tier(prob, registry.threshold),
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchTransactionRequest) -> BatchPredictionResponse:
    if registry.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train` first.")

    start = time.perf_counter()
    rows = [t.model_dump() for t in payload.transactions]
    df = pd.DataFrame(rows)[FEATURE_COLUMNS]

    probs = [float(p) for p in registry.model.predict_proba(df)[:, 1]]
    preds = [bool(p >= registry.threshold) for p in probs]
    total_latency_ms = round((time.perf_counter() - start) * 1000, 3)
    per_tx_latency = round(total_latency_ms / len(probs), 3)

    log_predictions(df, probs, preds)

    responses = [
        PredictionResponse(
            is_fraud=pred,
            fraud_probability=round(prob, 6),
            threshold_used=round(registry.threshold, 6),
            risk_tier=classify_risk_tier(prob, registry.threshold),
            latency_ms=per_tx_latency,
        )
        for prob, pred in zip(probs, preds)
    ]

    return BatchPredictionResponse(
        total_transactions=len(responses),
        flagged_fraud_count=sum(preds),
        latency_ms=total_latency_ms,
        predictions=responses,
    )
