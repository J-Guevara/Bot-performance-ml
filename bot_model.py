"""
bot_model.py
Predictive performance model for enterprise RPA bot fleets.

Trains two models:
  1. Failure classifier — predicts whether an execution will fail (Random Forest)
  2. Runtime regressor  — predicts execution runtime for capacity planning (Gradient Boost)

Also runs anomaly detection to surface degrading bots before SLA breach.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import LabelEncoder
from sklearn.metrics           import (classification_report, confusion_matrix,
                                        mean_absolute_error, r2_score)
from sklearn.pipeline          import Pipeline
from sklearn.preprocessing     import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ── DATA PREP ─────────────────────────────────────────────────────────────────

def load_and_prepare(path="data/bot_executions.csv"):
    df = pd.read_csv(path)

    # Encode categoricals
    le_bot = LabelEncoder()
    le_bu  = LabelEncoder()
    df["bot_id_enc"] = le_bot.fit_transform(df["bot_id"])
    df["bu_enc"]     = le_bu.fit_transform(df["business_unit"])

    # Rolling features: 7-day trailing success rate and avg runtime per bot
    df = df.sort_values(["bot_id", "date"]).reset_index(drop=True)
    df["rolling_success_7d"] = (
        df.groupby("bot_id")["success"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    df["rolling_runtime_7d"] = (
        df.groupby("bot_id")["runtime_sec"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )

    # Drift signal: how far are we into the year (0→1)
    df["time_drift"] = df["day_offset"] / 365.0

    return df, le_bot, le_bu


FEATURES_CLF = [
    "bot_id_enc", "bu_enc",
    "queue_depth", "memory_mb", "cpu_pct",
    "day_of_week", "is_month_end",
    "rolling_success_7d", "rolling_runtime_7d",
    "time_drift",
]

FEATURES_REG = FEATURES_CLF + ["success"]


# ── MODEL 1: FAILURE CLASSIFIER ───────────────────────────────────────────────

def train_failure_classifier(df):
    X = df[FEATURES_CLF]
    y = df["success"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 0]  # failure probability

    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="f1")

    results = {
        "model":          clf,
        "X_test":         X_test,
        "y_test":         y_test,
        "y_pred":         y_pred,
        "y_prob":         y_prob,
        "cv_f1_mean":     cv_scores.mean(),
        "cv_f1_std":      cv_scores.std(),
        "report":         classification_report(y_test, y_pred, target_names=["Failure", "Success"]),
        "feature_names":  FEATURES_CLF,
        "importances":    dict(zip(FEATURES_CLF, clf.feature_importances_)),
    }
    return results


# ── MODEL 2: RUNTIME REGRESSOR ────────────────────────────────────────────────

def train_runtime_regressor(df):
    # Only use successful runs for runtime modeling
    df_success = df[df["success"] == 1].copy()
    X = df_success[FEATURES_REG]
    y = df_success["runtime_sec"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    )
    reg.fit(X_train, y_train)

    y_pred = reg.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)

    results = {
        "model":         reg,
        "X_test":        X_test,
        "y_test":        y_test,
        "y_pred":        y_pred,
        "mae_seconds":   round(mae, 1),
        "r2_score":      round(r2, 4),
        "feature_names": FEATURES_REG,
        "importances":   dict(zip(FEATURES_REG, reg.feature_importances_)),
    }
    return results


# ── MODEL 3: ANOMALY DETECTION ────────────────────────────────────────────────

def detect_anomalies(df):
    """
    Isolation Forest on per-bot daily aggregates to flag bots
    showing unusual behavior — high failure rate, runtime spike, or
    queue depth surge — before they breach SLA.
    """
    daily = df.groupby(["date", "bot_id"]).agg(
        total_runs     =("success", "count"),
        failure_rate   =("success", lambda x: 1 - x.mean()),
        avg_runtime    =("runtime_sec", "mean"),
        avg_queue      =("queue_depth", "mean"),
        avg_memory     =("memory_mb", "mean"),
        avg_cpu        =("cpu_pct", "mean"),
    ).reset_index()

    feat_cols = ["failure_rate", "avg_runtime", "avg_queue", "avg_memory", "avg_cpu"]
    X = daily[feat_cols].fillna(0)

    iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    daily["anomaly_score"] = iso.fit_predict(X)
    daily["anomaly_raw"]   = iso.score_samples(X)
    daily["is_anomaly"]    = (daily["anomaly_score"] == -1).astype(int)

    anomalies = (
        daily[daily["is_anomaly"] == 1]
        .sort_values("anomaly_raw")
        .head(20)
        [["date", "bot_id", "failure_rate", "avg_runtime", "avg_queue", "is_anomaly"]]
    )
    return daily, anomalies


# ── MTTR ANALYSIS ─────────────────────────────────────────────────────────────

def mttr_analysis(df):
    """
    Simulates mean-time-to-resolution impact.
    Without the model: failures discovered reactively (avg 4.2hr lag).
    With the model: high-risk executions flagged proactively (avg 0.8hr lag).
    """
    monthly = df.groupby(["month", "bot_id"]).agg(
        total_runs   =("success", "count"),
        failures     =("success", lambda x: (1 - x).sum()),
        failure_rate =("success", lambda x: 1 - x.mean()),
        avg_runtime  =("runtime_sec", "mean"),
    ).reset_index()

    monthly["mttr_baseline_hrs"]  = 4.2  # reactive discovery
    monthly["mttr_proactive_hrs"] = 0.8  # model-flagged
    monthly["hours_saved"]        = (
        monthly["failures"] *
        (monthly["mttr_baseline_hrs"] - monthly["mttr_proactive_hrs"])
    )
    return monthly


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading and preparing data...")
    df, le_bot, le_bu = load_and_prepare()
    print(f"  Dataset: {len(df):,} executions across {df['bot_id'].nunique()} bots\n")

    print("Training Failure Classifier...")
    clf_results = train_failure_classifier(df)
    print(f"  Cross-Val F1: {clf_results['cv_f1_mean']:.3f} (+/- {clf_results['cv_f1_std']:.3f})")
    print(f"\n{clf_results['report']}")

    print("\nTop 5 failure predictors:")
    top5 = sorted(clf_results["importances"].items(), key=lambda x: x[1], reverse=True)[:5]
    for feat, imp in top5:
        bar = "█" * int(imp * 50)
        print(f"  {feat:<25} {bar}  {imp:.4f}")

    print("\n" + "="*55)
    print("Training Runtime Regressor...")
    reg_results = train_runtime_regressor(df)
    print(f"  MAE:  {reg_results['mae_seconds']}s")
    print(f"  R²:   {reg_results['r2_score']}")

    print("\n" + "="*55)
    print("Running Anomaly Detection...")
    daily_agg, anomalies = detect_anomalies(df)
    print(f"  Flagged {len(anomalies)} anomalous bot-day events")
    print(anomalies.to_string(index=False))

    print("\n" + "="*55)
    print("MTTR Improvement Analysis:")
    mttr = mttr_analysis(df)
    total_hrs = mttr["hours_saved"].sum()
    print(f"  Total resolution hours saved (proactive vs reactive): {total_hrs:,.0f} hrs")
    print(f"  Estimated MTTR reduction: {((4.2 - 0.8)/4.2)*100:.0f}%")
