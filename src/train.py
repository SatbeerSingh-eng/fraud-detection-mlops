"""End-to-end XGBoost fraud detection training pipeline with MLflow tracking."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    REFERENCE_DATA_PATH,
    REFERENCE_SAMPLE_SIZE,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_SIZE,
    XGB_PARAMS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    """Return the decision threshold that maximizes F1 score on the PR curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    if len(thresholds) == 0:
        return 0.5, 0.0

    # precision_recall_curve returns len(thresholds) + 1 precision/recall entries
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def load_and_validate_data(data_path: Path) -> pd.DataFrame:
    """Load raw dataset and verify required feature and target columns exist."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Place creditcard.csv in data/raw/ first."
        )

    df = pd.read_csv(data_path)
    required_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")

    return df


def train(data_path: Path = DATA_RAW_PATH) -> dict:
    """Run stratified split, train XGBoost, optimize threshold, log to MLflow, and save artifacts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s", data_path)
    df = load_and_validate_data(data_path)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    logger.info(
        "Dataset loaded: %d rows | Fraud cases: %d (%.3f%%)",
        len(df),
        int(y.sum()),
        float(y.mean() * 100),
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Save reference dataset for Evidently AI drift detection
    ref_df = X_train.copy()
    ref_df["target"] = y_train.values
    sample_n = min(REFERENCE_SAMPLE_SIZE, len(ref_df))
    ref_df.sample(n=sample_n, random_state=RANDOM_STATE).to_csv(REFERENCE_DATA_PATH, index=False)

    # Save held-out test set for standalone evaluation and drift simulation
    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)
    logger.info("Saved reference (%d rows) and test (%d rows) datasets.", sample_n, len(test_df))

    # Compute imbalance weighting strictly on training data (no leakage)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    if pos_count == 0:
        raise ValueError("Training split contains zero fraud examples.")
    scale_pos_weight = float(neg_count / pos_count)

    params = {**XGB_PARAMS, "scale_pos_weight": scale_pos_weight}

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        mlflow.log_params(params)

        logger.info("Training XGBClassifier with scale_pos_weight=%.2f ...", scale_pos_weight)
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_probs = model.predict_proba(X_test)[:, 1]
        pr_auc = float(average_precision_score(y_test, y_probs))
        roc_auc = float(roc_auc_score(y_test, y_probs))
        best_threshold, best_f1 = find_optimal_threshold(y_test.values, y_probs)

        y_pred = (y_probs >= best_threshold).astype(int)
        f1_at_default = float(f1_score(y_test, (y_probs >= 0.5).astype(int), zero_division=0))

        mlflow.log_metrics(
            {
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "best_f1": best_f1,
                "f1_at_0_5": f1_at_default,
                "optimal_threshold": best_threshold,
            }
        )

        logger.info(
            "Evaluation | PR-AUC: %.4f | ROC-AUC: %.4f | Best F1: %.4f @ threshold=%.4f",
            pr_auc,
            roc_auc,
            best_f1,
            best_threshold,
        )
        print("\nClassification Report (at optimal threshold):")
        print(classification_report(y_test, y_pred, digits=4))

        # Save production model + metadata JSON
        model.save_model(MODEL_PATH)

        metadata = {
            "model_type": "XGBClassifier",
            "mlflow_run_id": run.info.run_id,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "features": FEATURE_COLUMNS,
            "optimal_threshold": best_threshold,
            "metrics": {
                "pr_auc": round(pr_auc, 6),
                "roc_auc": round(roc_auc, 6),
                "best_f1": round(best_f1, 6),
            },
            "training_rows": len(X_train),
            "test_rows": len(X_test),
            "scale_pos_weight": round(scale_pos_weight, 4),
        }
        METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        mlflow.xgboost.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(METADATA_PATH))

        logger.info("Saved model to %s and metadata to %s", MODEL_PATH, METADATA_PATH)
        return metadata


if __name__ == "__main__":
    train()
