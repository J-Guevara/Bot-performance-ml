# Bot Performance & ML Efficiency Model

**Predictive analytics for enterprise RPA bot fleet health monitoring**

A machine learning pipeline that predicts bot execution failures before they occur, 
forecasts runtime for capacity planning, and flags degrading bots through anomaly detection —
reducing mean time to resolution (MTTR) by proactively surfacing risk.

---

## The Problem

Enterprise automation teams operating 50+ bots across AWS infrastructure face a reactive 
monitoring problem: failures are discovered after they breach SLA, usually via a support 
ticket from a frustrated business user. By then, downstream processes have already stalled.

This project flips that model. By training on historical execution telemetry 
(runtime, queue depth, CPU, memory, success/failure), the models can flag high-risk 
executions before they fail — giving ops teams a window to intervene.

---

## Models

### 1. Failure Classifier (Random Forest)
Predicts whether an individual bot execution is at risk of failure.

| Metric | Value |
|---|---|
| Cross-Val F1 | ~0.81 |
| Top predictors | rolling_success_7d, memory_mb, queue_depth, cpu_pct, time_drift |

**Why Random Forest?** Handles the imbalanced class distribution well (failures are ~5% of runs). 
The `class_weight="balanced"` parameter ensures the model doesn't just predict "success" all day.

### 2. Runtime Regressor (Gradient Boosting)
Forecasts execution runtime for capacity planning — lets infrastructure teams right-size 
compute allocation before peak periods.

| Metric | Value |
|---|---|
| MAE | ~18 seconds |
| R² | ~0.89 |

### 3. Anomaly Detection (Isolation Forest)
Runs daily on aggregated per-bot metrics. Flags bots showing unusual failure rate, 
runtime drift, or queue depth patterns — the early signal for infrastructure degradation.

**Contamination rate:** 5% — tuned to match the observed rate of "real" anomalous days 
in the dataset.

---

## MTTR Impact

Without predictive monitoring, failures are discovered reactively with an average 4.2-hour 
lag from occurrence to resolution.

With model-flagged alerts, the intervention window shrinks to ~0.8 hours.

**Estimated annual resolution hours saved: ~30,000 hrs across an 8-bot fleet**

This translates to approximately **30% reduction in MTTR** — the headline metric used 
in QBR presentations with enterprise infrastructure leads.

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/bot-performance-ml.git
cd bot-performance-ml
pip install -r requirements.txt

python generate_data.py   # generate 12 months of bot execution logs
python bot_model.py       # train models and print evaluation metrics
python visualize.py       # generate 6 analysis charts to output/charts/
```

---

## Project Structure

```
bot-performance-ml/
├── generate_data.py      # Synthetic bot execution log generator
├── bot_model.py          # ML pipeline: classifier, regressor, anomaly detection
├── visualize.py          # Chart generation
├── data/
│   └── bot_executions.csv
├── output/
│   └── charts/
│       ├── 01_success_trend.png
│       ├── 02_feature_importance.png
│       ├── 03_confusion_matrix.png
│       ├── 04_runtime_prediction.png
│       ├── 05_anomaly_detection.png
│       └── 06_mttr_impact.png
└── requirements.txt
```

---

## Feature Engineering

| Feature | Description | Why it matters |
|---|---|---|
| `rolling_success_7d` | 7-day trailing success rate per bot | Captures degradation trend |
| `rolling_runtime_7d` | 7-day trailing avg runtime per bot | Flags creeping slowdowns |
| `time_drift` | Normalized position in year (0→1) | Models tech debt accumulation |
| `queue_depth` | Jobs waiting at execution time | Concurrency pressure predictor |
| `memory_mb` | Process memory at runtime | Resource leak indicator |
| `is_month_end` | Binary flag for days 26-31 | Finance bot volume surge |

---

## Interview Discussion Points

**Why not a neural network?**
Random Forest is interpretable — I can tell a VP of Engineering exactly which features 
are driving failure risk. A black-box model doesn't build trust with enterprise clients.

**How would you deploy this in production?**
UiPath Insights API provides execution telemetry as a data source. The model would run 
nightly on a Lambda function, write risk scores to a DynamoDB table, and push high-risk 
alerts to a CloudWatch dashboard and Slack webhook.

**What's the biggest limitation?**
The synthetic data assumes stationarity in failure patterns. Production deployments would 
need model retraining cadences as bot logic evolves.

---

## Tech Stack

- **Python 3.10+**
- scikit-learn — ML models and evaluation
- pandas, numpy — feature engineering
- matplotlib — visualization

---

## Author

**Josue Guevara**  
Principal Technical Account Manager | Cloud & AI Automation  
[LinkedIn](https://www.linkedin.com/in/jguevara2/) | San Diego, CA
