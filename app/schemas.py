"""Pydantic v2 request and response schemas for the Fraud Detection API."""

from typing import List, Literal
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """Single credit card transaction payload matching the V1-V28 + Amount feature schema."""

    V1: float = Field(..., description="PCA component V1")
    V2: float = Field(..., description="PCA component V2")
    V3: float = Field(..., description="PCA component V3")
    V4: float = Field(..., description="PCA component V4")
    V5: float = Field(..., description="PCA component V5")
    V6: float = Field(..., description="PCA component V6")
    V7: float = Field(..., description="PCA component V7")
    V8: float = Field(..., description="PCA component V8")
    V9: float = Field(..., description="PCA component V9")
    V10: float = Field(..., description="PCA component V10")
    V11: float = Field(..., description="PCA component V11")
    V12: float = Field(..., description="PCA component V12")
    V13: float = Field(..., description="PCA component V13")
    V14: float = Field(..., description="PCA component V14")
    V15: float = Field(..., description="PCA component V15")
    V16: float = Field(..., description="PCA component V16")
    V17: float = Field(..., description="PCA component V17")
    V18: float = Field(..., description="PCA component V18")
    V19: float = Field(..., description="PCA component V19")
    V20: float = Field(..., description="PCA component V20")
    V21: float = Field(..., description="PCA component V21")
    V22: float = Field(..., description="PCA component V22")
    V23: float = Field(..., description="PCA component V23")
    V24: float = Field(..., description="PCA component V24")
    V25: float = Field(..., description="PCA component V25")
    V26: float = Field(..., description="PCA component V26")
    V27: float = Field(..., description="PCA component V27")
    V28: float = Field(..., description="PCA component V28")
    Amount: float = Field(..., ge=0.0, description="Transaction amount in USD (must be >= 0)")

    model_config = {
        "json_schema_extra": {
            "example": {
                **{f"V{i}": 0.0 for i in range(1, 29)},
                "Amount": 149.62,
            }
        }
    }


class BatchTransactionRequest(BaseModel):
    """Batch of up to 1,000 transactions for bulk inference."""

    transactions: List[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Real-time fraud scoring response."""

    is_fraud: bool
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    threshold_used: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Bulk scoring summary and per-transaction predictions."""

    total_transactions: int
    flagged_fraud_count: int
    latency_ms: float
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    threshold: float | None = None
