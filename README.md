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


