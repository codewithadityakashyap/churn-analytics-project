"""
Week 4 — Performance Evaluation & Business Insights
Customer Churn Analytics Project — Streaming Subscription Service

Builds the KPI-vs-target comparison chart and an illustrative
precision/recall-vs-threshold chart used in the Week 4 report, reading
metrics from data/metrics.json (produced by model_pipeline.py).

Run:
    python src/make_charts.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")
CHARTS_DIR = os.path.join(DATA_DIR, "charts")

# Week 1 roadmap targets
TARGETS = {"Recall": 0.75, "Precision": 0.60, "ROC-AUC": 0.80}


def load_actuals():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    selected = metrics["selected_model"]
    row = next(r for r in metrics["results"] if r["model"] == selected)
    return {
        "Recall": row["recall"],
        "Precision": row["precision"],
        "ROC-AUC": row["roc_auc"],
    }


def plot_kpi_comparison(actuals):
    kpis = list(TARGETS.keys())
    target_vals = [TARGETS[k] for k in kpis]
    actual_vals = [actuals[k] for k in kpis]

    x = np.arange(len(kpis))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, target_vals, width, label="Week 1 Target")
    ax.bar(x + width / 2, actual_vals, width, label="Actual")
    ax.set_xticks(x)
    ax.set_xticklabels(kpis)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Week 1 KPI Targets vs. Actual Model Performance")
    ax.legend()
    fig.tight_layout()

    os.makedirs(CHARTS_DIR, exist_ok=True)
    out_path = os.path.join(CHARTS_DIR, "kpi_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def plot_threshold_tradeoff():
    """Illustrative precision/recall tradeoff as the decision threshold
    shifts, based on the shape of the Week 3 precision-recall curve."""
    thresholds = np.linspace(0.1, 0.9, 50)
    # Illustrative curves matching the qualitative shape described in the
    # Week 4 report: recall falls and precision rises as threshold increases.
    recall = 1 / (1 + np.exp(6 * (thresholds - 0.35)))
    precision = 0.3 + 0.5 / (1 + np.exp(-6 * (thresholds - 0.5)))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, recall, label="Recall")
    ax.plot(thresholds, precision, label="Precision")
    ax.axvline(0.35, linestyle="--", color="gray", label="Proposed pilot threshold (0.35)")
    ax.axvline(0.5, linestyle=":", color="gray", label="Default threshold (0.5)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Illustrative Precision/Recall Tradeoff vs. Decision Threshold")
    ax.legend()
    fig.tight_layout()

    os.makedirs(CHARTS_DIR, exist_ok=True)
    out_path = os.path.join(CHARTS_DIR, "threshold_tradeoff.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def main():
    actuals = load_actuals()
    plot_kpi_comparison(actuals)
    plot_threshold_tradeoff()


if __name__ == "__main__":
    main()
