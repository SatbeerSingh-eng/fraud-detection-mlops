"""Send sample legitimate & fraudulent transactions from test.csv to the live FastAPI server."""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd
import requests

from src.config import FEATURE_COLUMNS, TEST_DATA_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Send sample transactions to the Fraud API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of FastAPI server")
    parser.add_argument("--n", type=int, default=50, help="Number of sample transactions to send")
    args = parser.parse_args()

    if not TEST_DATA_PATH.exists():
        print(f"Error: {TEST_DATA_PATH} not found. Run `python -m src.train` first.")
        sys.exit(1)

    df = pd.read_csv(TEST_DATA_PATH)
    fraud_rows = df[df["target"] == 1].head(min(10, args.n // 2))
    legit_rows = df[df["target"] == 0].head(max(1, args.n - len(fraud_rows)))
    sample_df = pd.concat([fraud_rows, legit_rows], ignore_index=True)

    health = requests.get(f"{args.url}/health", timeout=5)
    print("Health check:", health.status_code, health.json())

    # Test single prediction on first fraud row
    first_payload = sample_df.iloc[0][FEATURE_COLUMNS].to_dict()
    single_resp = requests.post(f"{args.url}/predict", json=first_payload, timeout=10)
    print("\nSingle /predict response (actual label =", int(sample_df.iloc[0]["target"]), "):")
    print(json.dumps(single_resp.json(), indent=2))

    # Send remaining rows via batch endpoint to populate production logs for drift monitoring
    batch_payload = {"transactions": sample_df[FEATURE_COLUMNS].to_dict(orient="records")}
    batch_resp = requests.post(f"{args.url}/predict/batch", json=batch_payload, timeout=15)
    result = batch_resp.json()
    print(
        f"\nBatch /predict/batch -> total={result['total_transactions']}, "
        f"flagged_fraud={result['flagged_fraud_count']}, latency={result['latency_ms']} ms"
    )


if __name__ == "__main__":
    main()
