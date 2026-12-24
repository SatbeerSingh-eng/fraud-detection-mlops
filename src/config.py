"""Centralized configuration for paths, features, and training hyperparameters."""

from pathlib import Path
import os

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = Path(os.getenv("DATA_RAW_PATH", PROJECT_ROOT / "data" / "raw" / "creditcard.csv"))
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_LOGS_DIR = PROJECT_ROOT / "data" / "logs"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Specific artifact paths
REFERENCE_DATA_PATH = DATA_PROCESSED_DIR / "reference.csv"
TEST_DATA_PATH = DATA_PROCESSED_DIR / "test.csv"
PRODUCTION_LOG_PATH = DATA_LOGS_DIR / "production_predictions.csv"
MODEL_PATH = MODEL_DIR / "xgboost_fraud.json"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Feature schema (V1..V28 + Amount)
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"

# Training & MLflow config
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection-xgboost")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:///{(PROJECT_ROOT / 'mlruns').as_posix()}")
RANDOM_STATE = 42
TEST_SIZE = 0.2
REFERENCE_SAMPLE_SIZE = 20000

# Default XGBoost hyperparameters
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "aucpr",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
