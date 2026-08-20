"""
Week 3 — Predictive Modeling & Visualization
Customer Churn Analytics Project — Streaming Subscription Service

Trains and compares Logistic Regression, Random Forest, and XGBoost on the
cleaned dataset produced by data_cleaning_pipeline.py, evaluates all three
on a held-out test set, and saves metrics + the selected model's supporting
charts.

Run:
    python src/model_pipeline.py
"""

import json
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CLEANED_PATH = os.path.join(DATA_DIR, "churn_data_cleaned.csv")
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")

RANDOM_STATE = 42


def load_split():
    df = pd.read_csv(CLEANED_PATH)
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")
    y = df["Churn"] if "Churn" in df.columns else df["churn"]
    if y.dtype == object:
        y = y.map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_models(y_train):
    log_reg = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    return {"Logistic Regression": log_reg, "Random Forest": rf, "XGBoost": xgb}


def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds),
                "recall": recall_score(y_test, preds),
                "f1": f1_score(y_test, preds),
                "roc_auc": roc_auc_score(y_test, proba),
            }
        )

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    return results_df


def cross_validate_best(model, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall")
    print(f"CV recall: mean={cv_scores.mean():.3f}, std={cv_scores.std():.3f}")
    return cv_scores


def main():
    X_train, X_test, y_train, y_test = load_split()
    models = build_models(y_train)

    results_df = evaluate_models(models, X_train, X_test, y_train, y_test)
    print(results_df.to_string(index=False))

    # Selected by ROC-AUC / recall, not raw accuracy — see reports/Week3.
    best_name = results_df.iloc[0]["model"]
    best_model = models[best_name]
    print(f"\nSelected model: {best_name}")

    cross_validate_best(best_model, X_train, y_train)

    cm = confusion_matrix(y_test, best_model.predict(X_test))
    print("Confusion matrix:\n", cm)

    with open(METRICS_PATH, "w") as f:
        json.dump(
            {
                "results": results_df.to_dict(orient="records"),
                "selected_model": best_name,
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
