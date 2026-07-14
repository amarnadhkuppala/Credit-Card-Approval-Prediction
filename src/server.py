"""
server.py
---------
Flask application for the Credit Card Approval Prediction project, built
with an app-factory (create_app) so it can be imported cleanly by both
the local dev entry point (run.py) and the Vercel serverless entry point
(api/index.py).

Routes:
    GET  /                  main UI (form + dashboard)
    GET  /api/meta          form field options / ranges + model metrics
    GET  /api/submissions   in-memory prediction history for this instance
    POST /api/predict       run a prediction for a submitted application

Submissions are kept in memory rather than on disk because serverless
filesystems (Vercel) are read-only at runtime; history simply resets on
a cold start.
"""

import json
import os
from datetime import datetime, timezone

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.features import add_derived_columns, select_model_columns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(ROOT_DIR, "models", "credit_model.joblib")
METRICS_FILE = os.path.join(ROOT_DIR, "models", "metrics.json")
META_FILE = os.path.join(ROOT_DIR, "models", "feature_meta.json")


class ModelBundle:
    """Lazily loads and caches the trained model + its metadata."""

    def __init__(self):
        self._model = None
        self._metrics = None
        self._meta = None

    @property
    def model(self):
        if self._model is None:
            self._model = joblib.load(MODEL_FILE)
        return self._model

    @property
    def metrics(self):
        if self._metrics is None:
            with open(METRICS_FILE) as f:
                self._metrics = json.load(f)
        return self._metrics

    @property
    def meta(self):
        if self._meta is None:
            with open(META_FILE) as f:
                self._meta = json.load(f)
        return self._meta


def _confidence_band(probability: float) -> str:
    if probability >= 0.75:
        return "Strong Approval"
    if probability >= 0.5:
        return "Likely Approval"
    if probability >= 0.25:
        return "Likely Rejection"
    return "Strong Rejection"


def _payload_to_record(payload: dict) -> dict:
    return {
        "CODE_GENDER": payload["gender"],
        "FLAG_OWN_CAR": payload["own_car"],
        "FLAG_OWN_REALTY": payload["own_realty"],
        "CNT_CHILDREN": int(payload["children"]),
        "AMT_INCOME_TOTAL": float(payload["income"]),
        "NAME_INCOME_TYPE": payload["income_type"],
        "NAME_EDUCATION_TYPE": payload["education"],
        "NAME_FAMILY_STATUS": payload["family_status"],
        "NAME_HOUSING_TYPE": payload["housing_type"],
        "DAYS_BIRTH": -int(float(payload["age"]) * 365),
        "DAYS_EMPLOYED": -int(float(payload["years_employed"]) * 365),
        "FLAG_WORK_PHONE": int(payload.get("work_phone", 0)),
        "FLAG_PHONE": int(payload.get("phone", 0)),
        "FLAG_EMAIL": int(payload.get("email", 0)),
        "OCCUPATION_TYPE": payload["occupation"],
        "CNT_FAM_MEMBERS": int(payload["family_members"]),
    }


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(ROOT_DIR, "templates"),
        static_folder=os.path.join(ROOT_DIR, "static"),
    )

    bundle = ModelBundle()
    submission_log: list = []
    MAX_HISTORY = 100

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/meta")
    def api_meta():
        return jsonify({"form_options": bundle.meta, "metrics": bundle.metrics})

    @app.route("/api/submissions")
    def api_submissions():
        return jsonify({"submissions": submission_log})

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(force=True)

        try:
            record = _payload_to_record(payload)
        except (KeyError, ValueError) as exc:
            return jsonify({"error": f"Invalid or missing field: {exc}"}), 400

        row = pd.DataFrame([record])
        row = add_derived_columns(row)
        X = select_model_columns(row)

        probability = float(bundle.model.predict_proba(X)[0, 1])
        approved = int(probability >= 0.5)

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
            "prediction": approved,
            "label": "Approved" if approved else "Rejected",
            "probability_approved": round(probability, 4),
            "confidence_band": _confidence_band(probability),
        }

        submission_log.insert(0, result)
        del submission_log[MAX_HISTORY:]

        return jsonify(result)

    return app
