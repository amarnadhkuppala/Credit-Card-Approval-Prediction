"""
train.py
--------
Trains the credit approval classifier on data/credit_card_approval.csv
and writes the fitted pipeline plus the metadata the web app needs.

Run:
    python -m src.train

Writes into models/:
    credit_model.joblib   sklearn Pipeline (preprocessing + classifier)
    metrics.json          evaluation metrics shown on the dashboard
    feature_meta.json     dropdown options / numeric ranges for the form
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    add_derived_columns,
    select_model_columns,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT_DIR, "data", "credit_card_approval.csv")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

MODEL_FILE = os.path.join(MODEL_DIR, "credit_model.joblib")
METRICS_FILE = os.path.join(MODEL_DIR, "metrics.json")
META_FILE = os.path.join(MODEL_DIR, "feature_meta.json")

RANDOM_STATE = 42


def make_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", classifier)])


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": None,  # filled in by caller
        "n_test": len(X_test),
        "model_type": "RandomForestClassifier",
    }

    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_COLUMNS))
    feature_names = NUMERIC_COLUMNS + cat_names
    importances = pipeline.named_steps["model"].feature_importances_
    top = np.argsort(importances)[::-1][:10]
    metrics["top_features"] = [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in top
    ]
    return metrics


def build_feature_meta(df: pd.DataFrame) -> dict:
    return {
        "categorical_options": {
            col: sorted(df[col].dropna().unique().tolist())
            for col in CATEGORICAL_COLUMNS
        },
        "numeric_ranges": {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": round(float(df[col].mean()), 2),
            }
            for col in NUMERIC_COLUMNS
        },
    }


def main():
    raw = pd.read_csv(DATA_CSV)
    df = add_derived_columns(raw)

    X = select_model_columns(df)
    y = df["TARGET"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    metrics["n_train"] = len(X_train)

    meta = build_feature_meta(df)

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2)
    joblib.dump(pipeline, MODEL_FILE)

    summary = {k: v for k, v in metrics.items() if k not in ("confusion_matrix", "top_features")}
    print("Training complete.")
    print(json.dumps(summary, indent=2))
    print(f"Model saved -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
