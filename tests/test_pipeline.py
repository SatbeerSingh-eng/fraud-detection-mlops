"""Unit tests for feature schema, threshold optimization, and business cost logic."""

import numpy as np
import pytest
from pydantic import ValidationError

from app.schemas import TransactionRequest
from src.config import FEATURE_COLUMNS


def test_feature_columns_schema():
    assert len(FEATURE_COLUMNS) == 29
    assert FEATURE_COLUMNS[0] == "V1"
    assert FEATURE_COLUMNS[-2] == "V28"
    assert FEATURE_COLUMNS[-1] == "Amount"


def test_transaction_schema_valid():
    payload = {f"V{i}": 0.1 * i for i in range(1, 29)}
    payload["Amount"] = 42.50
    tx = TransactionRequest(**payload)
    assert tx.Amount == 42.50
    assert tx.V1 == pytest.approx(0.1)


def test_transaction_schema_rejects_negative_amount():
    payload = {f"V{i}": 0.0 for i in range(1, 29)}
    payload["Amount"] = -10.0
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


def test_find_optimal_threshold_perfect_separation():
    from src.train import find_optimal_threshold

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_probs = np.array([0.05, 0.10, 0.15, 0.20, 0.85, 0.95])
    threshold, best_f1 = find_optimal_threshold(y_true, y_probs)
    assert 0.20 < threshold <= 0.85
    assert best_f1 == pytest.approx(1.0, abs=1e-4)
