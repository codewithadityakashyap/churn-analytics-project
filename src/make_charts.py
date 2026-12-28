"""
Week 4 — Charts for the reports
Customer Churn Analytics Project — Streaming Subscription Service

Draws every figure in reports/figures from data/metrics.json and
data/test_predictions.csv, both written by model_pipeline.py. No number is
typed in here except the Week 1 targets.

Run:
    python src/make_charts.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = os.path.join(os.path.dirname(__file__), "..")
METRICS_PATH = os.path.join(ROOT, "data", "metrics.json")
PREDICTIONS_PATH = os.path.join(ROOT, "data", "test_predictions.csv")
FIGURES_DIR = os.path.join(ROOT, "reports", "figures")

TARGETS = {"Recall": 0.75, "Precision": 0.60, "ROC-AUC": 0.80}  # Week 1 roadmap

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_COLORS = {
    "Random Forest": BLUE,
    "Logistic Regression": ORANGE,
    "XGBoost": AQUA,
}

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "legend.labelcolor": INK,
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, name), dpi=150)
    plt.close(fig)
    print("Saved reports/figures/" + name)


def grouped_bars(ax, groups, series, colors, label_size=9):
    """series: {name: [one value per group]}"""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width * 0.92, color=colors[i], label=name)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=label_size, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1)
    ax.grid(axis="y")
    ax.tick_params(length=0)
    ax.legend(ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.1))


def churn_by_contract(m):
    data = m["churn_by_contract"]
    names = ["Month-to-month", "One year", "Two year"]
    values = [data[k] * 100 for k in ("Month-To-Month", "One Year", "Two Year")]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh(names, values, height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("Customers who churned (%)")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.set_title("Month-to-month customers churn far more often")
    save(fig, "churn_by_contract.png")


def model_comparison(m):
    columns = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "ROC-AUC": "roc_auc",
    }
    rows = {r["model"]: r for r in m["results"]}
    series = {name: [rows[name][c] for c in columns.values()] for name in MODEL_COLORS}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped_bars(ax, list(columns), series, list(MODEL_COLORS.values()), label_size=8)
    ax.set_title(f"The three models score almost the same ({m['n_test']:,} test customers)")
    save(fig, "model_comparison.png")


def roc_curves(m, preds):
    auc = {r["model"]: r["roc_auc"] for r in m["results"]}
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    for name, color in MODEL_COLORS.items():
        fpr, tpr, _ = roc_curve(preds["actual"], preds[name])
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} ({auc[name]:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Random guess (0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.grid()
    ax.legend(loc="lower right", title="ROC-AUC", alignment="left")
    ax.set_title("ROC curves on the test set")
    save(fig, "roc_curves.png")


def confusion(m):
    cm = np.array(m["confusion_matrix"])
    notes = [["Correctly left alone", "False alarms"], ["Missed churners", "Churners caught"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#e9f3fe", BLUE]))
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.7 else INK
            ax.text(j, i - 0.06, f"{cm[i, j]:,}", ha="center", fontsize=20, color=color)
            ax.text(j, i + 0.2, notes[i][j], ha="center", fontsize=9, color=color)
    ax.set_xticks([0, 1], ["Predicted: stay", "Predicted: churn"])
    ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"{m['selected_model']} on {cm.sum():,} test customers")
    save(fig, "confusion_matrix.png")


def precision_recall(m, preds):
    precision, recall, _ = precision_recall_curve(preds["actual"], preds[m["selected_model"]])
    base = preds["actual"].mean()
    row = next(r for r in m["results"] if r["model"] == m["selected_model"])
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.plot(recall[:-1], precision[:-1], color=BLUE, linewidth=2)
    ax.axhline(base, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.01, base + 0.015, f"Flagging everyone: {base:.0%} precision", color=MUTED, fontsize=9)
    ax.plot(row["recall"], row["precision"], "o", color=BLUE, markersize=9, markeredgecolor="white")
    ax.annotate(
        f"Threshold 0.5\n{row['recall']:.0%} recall\n{row['precision']:.0%} precision",
        (row["recall"], row["precision"]),
        xytext=(12, 24),
        textcoords="offset points",
        ha="left",
        fontsize=9,
    )
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.grid()
    ax.set_title("Catching more churners costs precision")
    save(fig, "precision_recall_curve.png")


def probability_distribution(m, preds):
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, value, name, color in zip(axes, (0, 1), ("Stayed", "Churned"), (BLUE, ORANGE)):
        p = preds.loc[preds["actual"] == value, m["selected_model"]]
        ax.hist(p, bins=bins, weights=np.full(len(p), 100 / len(p)), color=color, rwidth=0.92)
        ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
        ax.set_ylabel("% of group")
        ax.grid(axis="y")
        ax.set_title(f"{name} ({len(p):,} customers)", fontsize=10, pad=4)
    axes[1].set_xlabel("Predicted churn probability (dashed line: 0.5 threshold)")
    fig.suptitle("The two groups overlap in the middle", x=0.02, ha="left", weight="bold")
    save(fig, "probability_distribution.png")


def importance(m):
    top = pd.Series(m["feature_importance"]).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(top.index, top.values, height=0.6, color=BLUE)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=9)
    ax.set_xlim(0, top.max() * 1.15)
    ax.set_xlabel("Drop in test ROC-AUC when the column is shuffled")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.set_title(f"What the {m['selected_model']} relies on most")
    save(fig, "feature_importance.png")


def kpi_vs_target(m):
    row = next(r for r in m["results"] if r["model"] == m["selected_model"])
    actual = [row["recall"], row["precision"], row["roc_auc"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    grouped_bars(
        ax, list(TARGETS), {"Week 1 target": list(TARGETS.values()), "Test result": actual}, [AXIS, BLUE]
    )
    ax.set_title("Recall and ROC-AUC meet the target, precision does not")
    save(fig, "kpi_vs_target.png")


def threshold_tradeoff(m):
    c = m["threshold_curve"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(c["threshold"], c["recall"], color=BLUE, linewidth=2)
    ax.plot(c["threshold"], c["precision"], color=ORANGE, linewidth=2)
    ax.text(0.25, 0.86, "Recall", weight="bold")
    ax.text(0.25, 0.30, "Precision", weight="bold")
    ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.51, 0.03, "Threshold used (0.5)", color=MUTED, fontsize=9)
    ax.set(xlabel="Decision threshold", ylabel="Score", xlim=(0, 0.9), ylim=(0, 1.05))
    ax.grid()
    ax.set_title("Raising the threshold trades recall for precision")
    save(fig, "threshold_tradeoff.png")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    with open(METRICS_PATH) as f:
        m = json.load(f)
    preds = pd.read_csv(PREDICTIONS_PATH)

    churn_by_contract(m)
    model_comparison(m)
    roc_curves(m, preds)
    confusion(m)
    precision_recall(m, preds)
    probability_distribution(m, preds)
    importance(m)
    kpi_vs_target(m)
    threshold_tradeoff(m)


if __name__ == "__main__":
    main()
