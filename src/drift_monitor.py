"""Post-deployment data drift monitoring powered by Evidently AI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from src.config import (
    FEATURE_COLUMNS,
    PRODUCTION_LOG_PATH,
    REFERENCE_DATA_PATH,
    REPORTS_DIR,
    TEST_DATA_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def simulate_drifted_data(base_df: pd.DataFrame, seed: int = 99) -> pd.DataFrame:
    """Inject realistic production covariate shift into key fraud features."""
    rng = np.random.default_rng(seed)
    drifted = base_df[FEATURE_COLUMNS].copy()

    # Simulate macroeconomic inflation / spend surge in transaction amounts
    drifted["Amount"] = drifted["Amount"] * rng.uniform(1.35, 1.85, size=len(drifted)) + 25.0

    # Simulate upstream PCA/feature drift on high-importance fraud signals
    for col, shift, noise in [("V14", -1.4, 0.8), ("V10", -1.1, 0.7), ("V4", 1.2, 0.6), ("V17", -0.9, 0.7)]:
        drifted[col] = drifted[col] + shift + rng.normal(0.0, noise, size=len(drifted))

    return drifted


def load_current_data(mode: str, sample_size: int = 5000) -> pd.DataFrame:
    """Load either live logged API predictions or a simulated drifted batch."""
    if mode == "production":
        if not PRODUCTION_LOG_PATH.exists():
            raise FileNotFoundError(
                f"No production logs found at {PRODUCTION_LOG_PATH}. "
                "Send traffic to FastAPI first or run with `--mode simulate`."
            )
        prod_df = pd.read_csv(PRODUCTION_LOG_PATH)
        if len(prod_df) < 30:
            logger.warning("Production log has only %d rows; drift statistics may be noisy.", len(prod_df))
        return prod_df[FEATURE_COLUMNS].copy()

    source_path = TEST_DATA_PATH if TEST_DATA_PATH.exists() else REFERENCE_DATA_PATH
    base_df = pd.read_csv(source_path)
    n = min(sample_size, len(base_df))
    base_sample = base_df.sample(n=n, random_state=42)
    return simulate_drifted_data(base_sample)


def run_drift_check(mode: str = "simulate", fail_on_drift: bool = False) -> dict:
    """Compare reference training distribution against current data and save HTML + JSON reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not REFERENCE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference dataset missing at {REFERENCE_DATA_PATH}. Run `python -m src.train` first."
        )

    reference_df = pd.read_csv(REFERENCE_DATA_PATH)[FEATURE_COLUMNS]
    current_df = load_current_data(mode=mode)

    logger.info(
        "Running Evidently AI Drift Report | mode=%s | reference=%d rows | current=%d rows",
        mode,
        len(reference_df),
        len(current_df),
    )

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=reference_df, current_data=current_df)

    html_path = REPORTS_DIR / f"data_drift_report_{mode}.html"
    report.save_html(str(html_path))

    report_dict = report.as_dict()
    drift_metric = report_dict["metrics"][0]["result"]
    drift_by_col = report_dict["metrics"][1]["result"].get("drift_by_columns", {})
    drifted_columns = [
        col for col, details in drift_by_col.items() if details.get("drift_detected", False)
    ]

    summary = {
        "mode": mode,
        "reference_rows": len(reference_df),
        "current_rows": len(current_df),
        "dataset_drift_detected": bool(drift_metric.get("dataset_drift", False)),
        "share_of_drifted_columns": round(float(drift_metric.get("share_of_drifted_columns", 0.0)), 4),
        "number_of_drifted_columns": int(drift_metric.get("number_of_drifted_columns", len(drifted_columns))),
        "drifted_columns": sorted(drifted_columns),
        "html_report_path": str(html_path),
    }

    json_path = REPORTS_DIR / f"drift_summary_{mode}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("HTML drift dashboard saved to %s", html_path)
    logger.info("Drift summary JSON saved to %s", json_path)
    print(json.dumps(summary, indent=2))

    if fail_on_drift and summary["dataset_drift_detected"]:
        logger.error("ALERT: Dataset drift detected! Trigger retraining pipeline.")
        sys.exit(1)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently AI data drift monitoring.")
    parser.add_argument(
        "--mode",
        choices=["simulate", "production"],
        default="simulate",
        help="Use 'simulate' to test with synthetic drift or 'production' to inspect FastAPI logs.",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with non-zero status code if dataset drift is detected (useful in CI/CD alerts).",
    )
    args = parser.parse_args()
    run_drift_check(mode=args.mode, fail_on_drift=args.fail_on_drift)


if __name__ == "__main__":
    main()
