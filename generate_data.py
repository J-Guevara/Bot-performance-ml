"""
generate_data.py
Generates 12 months of realistic RPA bot execution logs for an enterprise
automation environment — 8 bots across 4 business processes.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

BOTS = {
    "BOT-INV-001": {"process": "Invoice Processing",    "bu": "Finance",        "base_runtime": 145, "base_success": 0.962},
    "BOT-GL-002":  {"process": "GL Reconciliation",     "bu": "Finance",        "base_runtime": 280, "base_success": 0.941},
    "BOT-PO-003":  {"process": "PO Processing",         "bu": "Supply Chain",   "base_runtime": 92,  "base_success": 0.978},
    "BOT-INV-004": {"process": "Inventory Sync",        "bu": "Supply Chain",   "base_runtime": 38,  "base_success": 0.991},
    "BOT-TKT-005": {"process": "Ticket Routing",        "bu": "Customer Svc",   "base_runtime": 22,  "base_success": 0.985},
    "BOT-ONB-006": {"process": "Onboarding Automation", "bu": "HR Ops",         "base_runtime": 410, "base_success": 0.933},
    "BOT-PAT-007": {"process": "Patch Deployment",      "bu": "IT Infra",       "base_runtime": 620, "base_success": 0.947},
    "BOT-AUD-008": {"process": "Audit Log Collection",  "bu": "Compliance",     "base_runtime": 185, "base_success": 0.958},
}

EXCEPTION_TYPES = [
    "SelectorNotFoundException",
    "ApplicationNotRespondingException",
    "BusinessRuleException",
    "AuthenticationException",
    "TimeoutException",
    "DataValidationException",
    "NetworkException",
]


def generate_execution_logs():
    records = []
    start = datetime(2024, 1, 1)

    for day_offset in range(365):
        date = start + timedelta(days=day_offset)
        month = date.strftime("%Y-%m")

        # Simulate a weekend volume drop
        daily_vol_factor = 0.25 if date.weekday() >= 5 else 1.0
        # Month-end surge for finance bots
        monthend_factor  = 1.6 if date.day >= 26 else 1.0

        for bot_id, meta in BOTS.items():
            # Each bot runs 40-180 times per business day
            base_runs = int(np.random.normal(95, 18) * daily_vol_factor)
            if meta["bu"] == "Finance":
                base_runs = int(base_runs * monthend_factor)
            base_runs = max(base_runs, 0)

            for _ in range(base_runs):
                # Gradual degradation: runtime creeps up ~0.03% per day
                drift      = 1 + (day_offset * 0.0003)
                # Random maintenance windows add spike noise
                noise      = np.random.lognormal(0, 0.12)
                runtime    = max(round(meta["base_runtime"] * drift * noise, 1), 1)

                # Success probability dips slightly over time (tech debt)
                success_drift = max(meta["base_success"] - (day_offset * 0.00008), 0.88)
                success       = np.random.random() < success_drift

                exception_type = None if success else np.random.choice(EXCEPTION_TYPES, p=[
                    0.28, 0.18, 0.15, 0.12, 0.11, 0.09, 0.07
                ])

                # Queue depth and memory — correlated features
                queue_depth    = int(np.random.exponential(12))
                memory_mb      = round(np.random.normal(380, 60) + (queue_depth * 2.4), 0)
                cpu_pct        = round(np.random.normal(34, 12) + (runtime / 60 * 1.8), 1)
                cpu_pct        = min(max(cpu_pct, 2), 98)

                records.append({
                    "date":           date.strftime("%Y-%m-%d"),
                    "month":          month,
                    "bot_id":         bot_id,
                    "process_name":   meta["process"],
                    "business_unit":  meta["bu"],
                    "runtime_sec":    runtime,
                    "success":        int(success),
                    "exception_type": exception_type if exception_type else "None",
                    "queue_depth":    queue_depth,
                    "memory_mb":      memory_mb,
                    "cpu_pct":        cpu_pct,
                    "day_of_week":    date.weekday(),
                    "is_month_end":   int(date.day >= 26),
                    "day_offset":     day_offset,
                })

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_execution_logs()
    df.to_csv("data/bot_executions.csv", index=False)
    print(f"Generated bot_executions.csv — {len(df):,} rows")
    print(f"\nBot summary:")
    print(df.groupby("bot_id").agg(
        runs=("success", "count"),
        success_rate=("success", "mean"),
        avg_runtime=("runtime_sec", "mean")
    ).round(3).to_string())
