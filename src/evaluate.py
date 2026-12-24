"""Standalone model evaluation script with PR curve plot and business cost analysis."""

from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    TEST_DATA_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def compute_business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amounts: np.ndarray,
    review_cost_per_alert: float = 5.0,
) -> dict:
    """Estimate financial impact: missed fraud losses vs. manual alert review costs."""
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    tp_mask = (y_true == 1) & (y_pred == 1)

    missed_fraud_loss = float(amounts[fn_mask].sum())
    prevented_fraud_value = float(amounts[tp_mask].sum())
    false_alarm_review_cost = float(fp_mask.sum() * review_cost_per_alert)
    total_fraud_exposure = float(amounts[y_true == 1].sum())

    return {
        "total_fraud_exposure_usd": round(total_fraud_exposure, 2),
        "prevented_fraud_usd": round(prevented_fraud_value, 2),
        "missed_fraud_loss_usd": round(missed_fraud_loss, 2),
        "false_alarm_review_cost_usd": round(false_alarm_review_cost, 2),
        "net_savings_usd": round(prevented_fraud_value - false_alarm_review_cost, 2),
    }


def evaluate() -> dict:
    """Load saved model & held-out test set, compute metrics, and generate PR curve chart."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Model artifacts missing. Run `python -m src.train` first.")
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError("Test dataset missing. Run `python -m src.train` first.")

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    threshold = float(metadata["optimal_threshold"])

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    test_df = pd.read_csv(TEST_DATA_PATH)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"].astype(int).values
    amounts = test_df["Amount"].values

    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred = (y_probs >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_test, y_probs))
    roc_auc = float(roc_auc_score(y_test, y_probs))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    business_impact = compute_business_cost(y_test, y_pred, amounts)

    # Save Precision-Recall Curve figure
    precisions, recalls, _ = precision_recall_curve(y_test, y_probs)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recalls, precisions, linewidth=2, color="#1f4e78", label=f"XGBoost (PR-AUC = {pr_auc:.4f})")
    ax.scatter([recall], [precision], color="#c0392b", zorder=5, label=f"Operating Point (t={threshold:.3f})")
    ax.set_xlabel("Recall (Fraud Capture Rate)")
    ax.set_ylabel("Precision (Alert Accuracy)")
    ax.set_title("Precision-Recall Curve — Fraud Detection Model")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()

    pr_curve_path = REPORTS_DIR / "precision_recall_curve.png"
    fig.savefig(pr_curve_path, dpi=150)
    plt.close(fig)

    summary = {
        "threshold": threshold,
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "business_impact": business_impact,
    }

    summary_path = REPORTS_DIR / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Evaluation Summary saved to %s", summary_path)
    logger.info("PR Curve saved to %s", pr_curve_path)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    evaluate()
