"""
visualize.py
Generates analysis charts for the Bot Performance ML model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os
import warnings
warnings.filterwarnings("ignore")

from bot_model import load_and_prepare, train_failure_classifier, train_runtime_regressor, detect_anomalies, mttr_analysis

PALETTE = {
    "primary":   "#1B2A6B",
    "secondary": "#3D52A0",
    "accent":    "#F5A623",
    "danger":    "#C0392B",
    "success":   "#1E8449",
    "neutral":   "#7F8C8D",
    "white":     "#FFFFFF",
    "text":      "#1A1A2E",
    "grid":      "#E8ECF0",
    "light":     "#F0F2F8",
}

BOT_COLORS = ["#1B2A6B","#3D52A0","#6B7FBF","#9BADD4","#C0CBD9","#E8EAED","#F5A623","#C0392B"]

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.spines.left": False,
    "axes.grid":        True,
    "grid.color":       PALETTE["grid"],
    "grid.linewidth":   0.6,
    "axes.facecolor":   PALETTE["white"],
    "figure.facecolor": PALETTE["light"],
    "text.color":       PALETTE["text"],
    "axes.labelcolor":  PALETTE["text"],
})

os.makedirs("output/charts", exist_ok=True)


# ── CHART 1: Bot Success Rate by Month ───────────────────────────────────────
def chart_success_trend(df):
    monthly = df.groupby(["month", "bot_id"]).agg(
        success_rate=("success", "mean")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(PALETTE["white"])
    bots = monthly["bot_id"].unique()
    for i, bot in enumerate(bots):
        sub = monthly[monthly["bot_id"] == bot]
        ax.plot(sub["month"], sub["success_rate"] * 100,
                label=bot, linewidth=1.8, marker="o",
                markersize=3.5, color=BOT_COLORS[i % len(BOT_COLORS)])

    ax.axhline(95, color=PALETTE["danger"], linewidth=1.2, linestyle="--", alpha=0.7, label="95% SLA threshold")
    ax.set_ylabel("Success Rate (%)", labelpad=8)
    ax.set_title("Bot Success Rate Trend — Monthly 2024", fontsize=13,
                 fontweight="bold", pad=14, loc="left")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax.set_ylim(86, 101)
    plt.xticks(rotation=35, ha="right", fontsize=8)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0, ncol=2)
    plt.tight_layout()
    plt.savefig("output/charts/01_success_trend.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 01_success_trend.png")


# ── CHART 2: Feature Importance ──────────────────────────────────────────────
def chart_feature_importance(clf_results):
    imp = sorted(clf_results["importances"].items(), key=lambda x: x[1])
    features = [i[0].replace("_", " ") for i in imp]
    values   = [i[1] for i in imp]
    colors   = [PALETTE["danger"] if v > 0.12 else PALETTE["secondary"] for v in values]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(PALETTE["white"])
    bars = ax.barh(features, values, color=colors, edgecolor="none", height=0.6)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5, color=PALETTE["text"])

    ax.set_xlabel("Feature Importance (Gini)", labelpad=8)
    ax.set_title("Failure Prediction — Feature Importance", fontsize=13,
                 fontweight="bold", pad=14, loc="left")
    ax.set_xlim(0, max(values) * 1.25)
    ax.grid(axis="x"); ax.grid(axis="y", alpha=0)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=PALETTE["danger"],    label="High impact (>12%)"),
        Patch(facecolor=PALETTE["secondary"], label="Supporting feature"),
    ], framealpha=0, fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig("output/charts/02_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 02_feature_importance.png")


# ── CHART 3: Confusion Matrix ─────────────────────────────────────────────────
def chart_confusion_matrix(clf_results):
    cm  = confusion_matrix(clf_results["y_test"], clf_results["y_pred"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    fig.patch.set_facecolor(PALETTE["white"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Failure", "Success"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Failure Classifier — Confusion Matrix\nCV F1: {clf_results['cv_f1_mean']:.3f}",
                 fontsize=11, fontweight="bold", pad=10)
    ax.spines[:].set_visible(False)
    plt.tight_layout()
    plt.savefig("output/charts/03_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 03_confusion_matrix.png")


# ── CHART 4: Predicted vs Actual Runtime ─────────────────────────────────────
def chart_runtime_prediction(reg_results):
    sample_idx = np.random.choice(len(reg_results["y_test"]), size=1200, replace=False)
    y_true = np.array(reg_results["y_test"])[sample_idx]
    y_pred = reg_results["y_pred"][sample_idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["white"])
    ax.scatter(y_true, y_pred, alpha=0.25, s=12,
               color=PALETTE["secondary"], edgecolors="none")

    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, color=PALETTE["danger"], linewidth=1.5, linestyle="--", label="Perfect prediction")

    ax.set_xlabel("Actual Runtime (seconds)", labelpad=8)
    ax.set_ylabel("Predicted Runtime (seconds)", labelpad=8)
    ax.set_title(f"Runtime Regressor — Predicted vs Actual\nMAE: {reg_results['mae_seconds']}s   R²: {reg_results['r2_score']}",
                 fontsize=11, fontweight="bold", pad=10, loc="left")
    ax.legend(framealpha=0)
    plt.tight_layout()
    plt.savefig("output/charts/04_runtime_prediction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 04_runtime_prediction.png")


# ── CHART 5: Anomaly Detection Timeline ──────────────────────────────────────
def chart_anomalies(df):
    daily_agg, anomalies = detect_anomalies(df)
    bot_focus = "BOT-GL-002"
    sub = daily_agg[daily_agg["bot_id"] == bot_focus].copy()
    sub_anom = sub[sub["is_anomaly"] == 1]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    fig.patch.set_facecolor(PALETTE["white"])

    x = range(len(sub))
    axes[0].plot(x, sub["failure_rate"] * 100, color=PALETTE["secondary"],
                 linewidth=1.5, label="Failure rate")
    axes[0].scatter(
        [list(sub.index).index(i) for i in sub_anom.index if i in list(sub.index)],
        sub_anom["failure_rate"].values * 100,
        color=PALETTE["danger"], s=40, zorder=5, label="Anomaly flagged"
    )
    axes[0].axhline(5.9, color=PALETTE["danger"], linewidth=1, linestyle="--", alpha=0.6)
    axes[0].set_ylabel("Failure Rate (%)")
    axes[0].set_title(f"Isolation Forest Anomaly Detection — {bot_focus} (GL Reconciliation)",
                      fontsize=12, fontweight="bold", loc="left")
    axes[0].legend(framealpha=0, fontsize=8.5)

    axes[1].plot(x, sub["avg_runtime"], color=PALETTE["primary"], linewidth=1.5)
    axes[1].scatter(
        [list(sub.index).index(i) for i in sub_anom.index if i in list(sub.index)],
        sub_anom["avg_runtime"].values,
        color=PALETTE["danger"], s=40, zorder=5
    )
    axes[1].set_ylabel("Avg Runtime (sec)")
    axes[1].set_xlabel("Day (2024)")

    for ax in axes:
        ax.set_facecolor(PALETTE["white"])
        ax.grid(True, linewidth=0.5)
        ax.spines["left"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("output/charts/05_anomaly_detection.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 05_anomaly_detection.png")


# ── CHART 6: MTTR Impact ─────────────────────────────────────────────────────
def chart_mttr(df):
    mttr = mttr_analysis(df)
    monthly_hrs = mttr.groupby("month")["hours_saved"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor(PALETTE["white"])
    ax.bar(monthly_hrs["month"], monthly_hrs["hours_saved"],
           color=PALETTE["success"], alpha=0.85, edgecolor="none")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f} hrs"))
    ax.set_xlabel("Month", labelpad=8)
    ax.set_title("Estimated Resolution Hours Saved (Proactive vs Reactive MTTR) — 2024",
                 fontsize=12, fontweight="bold", pad=14, loc="left")
    total = monthly_hrs["hours_saved"].sum()
    ax.text(0.98, 0.92, f"Total hours saved: {total:,.0f}", transform=ax.transAxes,
            ha="right", fontsize=10, fontweight="bold", color=PALETTE["success"])
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig("output/charts/06_mttr_impact.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 06_mttr_impact.png")


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data and training models...")
    df, le_bot, le_bu = load_and_prepare()
    clf_results = train_failure_classifier(df)
    reg_results = train_runtime_regressor(df)

    print("Generating charts...")
    chart_success_trend(df)
    chart_feature_importance(clf_results)
    chart_confusion_matrix(clf_results)
    chart_runtime_prediction(reg_results)
    chart_anomalies(df)
    chart_mttr(df)
    print("\nAll charts saved to output/charts/")
