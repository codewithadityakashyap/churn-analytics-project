"""
Week 3 — Predictive Modeling
Customer Churn Analytics Project — Streaming Subscription Service

Compares Logistic Regression, Random Forest and XGBoost on the cleaned data
from data_cleaning_pipeline.py.

How the evaluation works:
1. Hold out 20% of customers (stratified on churn) as a test set.
2. Compare the models with 5-fold cross-validation on the other 80%.
3. Select the model with the best cross-validated ROC-AUC.
4. Score the models once on the test set.

Scaling and encoding sit inside the scikit-learn Pipeline, so each fold fits
them on its own training rows only (no data leakage).

Run:
    python src/model_pipeline.py
"""

import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CLEANED_PATH = os.path.join(DATA_DIR, "churn_data_cleaned.csv")
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "test_predictions.csv")

RANDOM_STATE = 42
N_JOBS = 4

# Generated with random numbers, so they are left out of the main model.
SIMULATED_COLS = [
    "primary_device",
    "weekly_viewing_hours",
    "support_tickets",
    "avg_resolution_time",
    "buffering_events",
    "on_discount",
    "has_support_history",
]


def load_data():
    # keep_default_na=False: the category "No" etc. is text, never missing
    df = pd.read_csv(CLEANED_PATH, keep_default_na=False)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn", "customerID"])
    return df, X, y


def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(drop="first"), categorical),
        ]
    )


def build_models(X, y_train):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        ),
    }
    return {
        name: Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        for name, model in models.items()
    }


def cross_validate_models(models, X_train, y_train, cv):
    rows = []
    for name, model in models.items():
        s = cross_validate(
            model, X_train, y_train, cv=cv, scoring=["roc_auc", "recall", "precision"]
        )
        rows.append(
            {
                "model": name,
                "roc_auc_mean": s["test_roc_auc"].mean(),
                "roc_auc_std": s["test_roc_auc"].std(),
                "recall_mean": s["test_recall"].mean(),
                "recall_std": s["test_recall"].std(),
                "precision_mean": s["test_precision"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)


def evaluate_on_test(models, X_train, X_test, y_train, y_test):
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds),
                "recall": recall_score(y_test, preds),
                "f1": f1_score(y_test, preds),
                "roc_auc": roc_auc_score(y_test, proba),
            }
        )
    return pd.DataFrame(rows)


def threshold_table(y_true, proba, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Precision and recall at a few decision thresholds."""
    return [
        {
            "threshold": t,
            "precision": precision_score(y_true, proba >= t),
            "recall": recall_score(y_true, proba >= t),
            "share_flagged": float((proba >= t).mean()),
        }
        for t in thresholds
    ]


def feature_importance(model, X_test, y_test):
    """How much test ROC-AUC drops when one column is shuffled."""
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE
    )
    drops = pd.Series(result.importances_mean, index=X_test.columns)
    return drops.sort_values(ascending=False)


def main():
    df, X_all, y = load_data()
    X = X_all.drop(columns=SIMULATED_COLS)

    train_idx, test_idx = train_test_split(
        X.index, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Model selection uses the training set only
    models = build_models(X, y_train)
    cv_df = cross_validate_models(models, X_train, y_train, cv)
    best_name = cv_df.iloc[0]["model"]
    print("Cross-validation:\n", cv_df.round(3).to_string(index=False))
    print("Selected model:", best_name)

    # Same comparison with the simulated streaming columns added
    sim_df = cross_validate_models(
        build_models(X_all, y_train), X_all.loc[train_idx], y_train, cv
    )
    print("\nWith simulated columns:\n", sim_df.round(3).to_string(index=False))

    # Precision/recall at each threshold, from out-of-fold training predictions
    oof = cross_val_predict(
        models[best_name], X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    step = max(1, len(thr) // 200)

    test_df = evaluate_on_test(models, X_train, X_test, y_train, y_test)
    cm = confusion_matrix(y_test, models[best_name].predict(X_test))
    print("\nTest set:\n", test_df.round(3).to_string(index=False))
    print("Confusion matrix (rows = actual stay/churn):\n", cm)

    importance = feature_importance(models[best_name], X_test, y_test)
    print("\nTop features (drop in ROC-AUC when shuffled):\n", importance.head(8).round(4))

    thresholds = threshold_table(y_train, oof)
    print("\nThresholds (cross-validated):\n", pd.DataFrame(thresholds).round(3))

    predictions = pd.DataFrame({"actual": y_test})
    for name, model in models.items():
        predictions[name] = model.predict_proba(X_test)[:, 1]
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    churn_by_contract = y.groupby(df["Contract"]).agg(["mean", "size"])
    print("\nChurn by contract:\n", churn_by_contract.round(3))

    with open(METRICS_PATH, "w") as f:
        json.dump(
            {
                "n_customers": len(df),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "churn_rate": y.mean(),
                "selected_model": best_name,
                "results": test_df.to_dict(orient="records"),
                "cross_validation": cv_df.to_dict(orient="records"),
                "cross_validation_with_simulated": sim_df.to_dict(orient="records"),
                "confusion_matrix": cm.tolist(),
                "churn_by_contract": churn_by_contract["mean"].to_dict(),
                "feature_importance": importance.to_dict(),
                "threshold_table": thresholds,
                "threshold_curve": {
                    "threshold": thr[::step].tolist(),
                    "precision": prec[:-1][::step].tolist(),
                    "recall": rec[:-1][::step].tolist(),
                },
            },
            f,
            indent=2,
        )
    print("\nSaved data/metrics.json and data/test_predictions.csv")


if __name__ == "__main__":
    main()
