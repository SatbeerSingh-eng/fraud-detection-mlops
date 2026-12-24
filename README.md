# Real-Time Financial Fraud Detection & Drift Monitoring System

An end-to-end, production-oriented Machine Learning system for detecting fraudulent credit card transactions under severe class imbalance, served via **FastAPI**, tracked with **MLflow**, containerized with **Docker**, and monitored for post-deployment covariate shift with **Evidently AI**.

---

## Business Problem & Engineering Highlights

Credit card fraud represents less than **0.3%** of total transaction volume, making standard accuracy metrics misleading and naive oversampling prone to data leakage. This system addresses production ML realities:

* **Imbalance-Aware Training:** Uses stratified splitting + native XGBoost `scale_pos_weight` and evaluates on **PR-AUC (Average Precision)** instead of Accuracy.
* **Cost-Aware Threshold Tuning:** Automatically selects the optimal probability threshold on the Precision-Recall curve and reports business impact (prevented fraud vs. false-alarm review cost).
* **Real-Time & Batch Serving:** FastAPI microservice with Pydantic v2 validation, risk tiering (`LOW` / `MEDIUM` / `HIGH`), latency tracking, and automatic request logging.
* **Post-Deployment Drift Monitoring:** Evidently AI pipeline comparing live/simulated production traffic against training reference distributions to generate interactive HTML dashboards and JSON alerts.
* **Production Hygiene:** Experiment tracking (MLflow), unit tests (Pytest), CI workflow (GitHub Actions), and Docker containerization.

---

## System Architecture

```text
┌───────────────────┐     ┌─────────────────────────┐     ┌──────────────────────────┐
│  Raw Transactions │────▶│  Training Pipeline      │────▶│  MLflow Experiment Store │
│ (creditcard.csv)  │     │  (src/train.py)         │     │  + Model Artifacts       │
└───────────────────┘     │  • Stratified Split     │     │  (xgboost_fraud.json)    │
                          │  • XGBoost + PR-AUC     │     └────────────┬─────────────┘
                          │  • Threshold Tuning     │                  │
                          └───────────┬─────────────┘                  ▼
                                      │                   ┌──────────────────────────┐
                                      │ reference.csv     │  FastAPI Inference API   │
                                      │                   │  (app/main.py)           │
                                      ▼                   │  • POST /predict         │
                          ┌─────────────────────────┐     │  • POST /predict/batch   │
                          │  Evidently AI Monitor   │◀────│  • Production CSV Logger │
                          │  (src/drift_monitor.py) │     └──────────────────────────┘
                          │  • HTML Drift Dashboard │
                          │  • JSON Drift Alerting  │
                          └─────────────────────────┘
```

---

## Repository Structure

```text
fraud-detection-mlops/
├── .github/workflows/ci.yml        # Automated GitHub Actions test pipeline
├── app/
│   ├── main.py                     # FastAPI inference server + request logger
│   └── schemas.py                  # Pydantic v2 input/output validation
├── data/
│   ├── raw/creditcard.csv          # Included 26k-row synthetic test dataset
│   ├── processed/                  # Reference & held-out test splits
│   └── logs/                       # Logged API inference traffic
├── models/                         # Trained XGBoost model & metadata JSON
├── reports/                        # Evaluation plots & Evidently HTML reports
├── scripts/
│   └── send_sample_requests.py     # Client script to send sample API traffic
├── src/
│   ├── config.py                   # Centralized paths & hyperparameters
│   ├── train.py                    # Training + threshold tuning + MLflow logging
│   ├── evaluate.py                 # Confusion matrix, PR curve & business cost
│   └── drift_monitor.py            # Evidently AI drift monitoring & simulation
├── tests/
│   ├── test_api.py                 # FastAPI endpoint tests
│   └── test_pipeline.py            # Schema & threshold unit tests
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

---

## Quick Start (Runs Out-of-the-Box)

A **26,000-row synthetic test dataset** (`data/raw/creditcard.csv`) is included so you can run the entire pipeline immediately. For final portfolio benchmarks, replace it with the full 284,807-row [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

### 1. Create Environment & Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Train Model & Inspect MLflow UI
```bash
python -m src.train
mlflow ui
# Open http://127.0.0.1:5000
```

### 3. Run Standalone Evaluation & Business Cost Analysis
```bash
python -m src.evaluate
# Outputs reports/evaluation_summary.json and reports/precision_recall_curve.png
```

### 4. Start the FastAPI Inference Server
```bash
uvicorn app.main:app --reload
# Interactive Swagger Docs: http://127.0.0.1:8000/docs
```

In a second terminal, send test transactions:
```bash
python -m scripts.send_sample_requests --n 100
```

### 5. Generate Evidently AI Drift Report
```bash
# Option A: Simulate drifted production traffic immediately
python -m src.drift_monitor --mode simulate

# Option B: Analyze real traffic logged by FastAPI
python -m src.drift_monitor --mode production
```
Open `reports/data_drift_report_simulate.html` in your browser to inspect feature-by-feature drift charts.

### 6. Run Unit Tests
```bash
pytest -v
```

### 7. Run with Docker
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 -v $(pwd)/models:/app/models fraud-detection-api
```
Or launch both FastAPI and MLflow together:
```bash
docker compose up --build
```

---

## Sample API Request & Response

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"V1":0,"V2":0,"V3":-3.1,"V4":2.5,"V5":0,"V6":0,"V7":0,"V8":0,"V9":0,"V10":-3.2,"V11":2.1,"V12":-3.4,"V13":0,"V14":-4.2,"V15":0,"V16":0,"V17":-3.0,"V18":0,"V19":0,"V20":0,"V21":0,"V22":0,"V23":0,"V24":0,"V25":0,"V26":0,"V27":0,"V28":0,"Amount":425.00}'
```

```json
{
  "is_fraud": true,
  "fraud_probability": 0.98412,
  "threshold_used": 0.74231,
  "risk_tier": "HIGH",
  "latency_ms": 4.215
}
```
