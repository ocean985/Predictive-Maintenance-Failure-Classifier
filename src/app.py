"""
CS 480 Final Project - Predictive Maintenance Failure Classifier
Flask web application for serving predictions from the trained model.

Run with:
    python src/app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
INFO_PATH  = ROOT / "models" / "model_info.json"

# ── Load model & metadata once at startup ────────────────────────────────────
model = joblib.load(MODEL_PATH)

with open(INFO_PATH, encoding="utf-8") as f:
    model_info = json.load(f)

FEATURE_ORDER = model_info["feature_order"]          # ["type", "air_temp", ...]
THRESHOLD     = model_info["classification_threshold"]  # 0.45
TYPE_VALUES   = model_info["type_values"]            # ["L", "M", "H"]

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    """
    GET  → render the blank input form.
    POST → read sensor values, run prediction, render result.
    """
    result = None
    form_values = {}   # keeps user inputs visible after submission
    error = None

    if request.method == "POST":
        try:
            # --- collect & validate form inputs ----------------------------
            machine_type = request.form.get("type", "").strip().upper()
            if machine_type not in TYPE_VALUES:
                raise ValueError(f"Machine type must be one of {TYPE_VALUES}.")

            def get_float(field, label, low, high):
                raw = request.form.get(field, "").strip()
                if not raw:
                    raise ValueError(f"{label} is required.")
                val = float(raw)
                if not (low <= val <= high):
                    raise ValueError(f"{label} must be between {low} and {high}.")
                return val

            air_temp     = get_float("air_temp",     "Air Temperature",     250.0, 400.0)
            process_temp = get_float("process_temp",  "Process Temperature", 250.0, 400.0)
            rpm          = get_float("rpm",           "Rotational Speed",      0.0, 5000.0)
            torque       = get_float("torque",        "Torque",                0.0, 300.0)
            tool_wear    = get_float("tool_wear",     "Tool Wear",             0.0, 500.0)

            form_values = {
                "type":         machine_type,
                "air_temp":     air_temp,
                "process_temp": process_temp,
                "rpm":          rpm,
                "torque":       torque,
                "tool_wear":    tool_wear,
            }

            # --- build a one-row DataFrame in the same column order the model expects ---
            X = pd.DataFrame([{
                "type":         machine_type,
                "air_temp":     air_temp,
                "process_temp": process_temp,
                "rpm":          rpm,
                "torque":       torque,
                "tool_wear":    tool_wear,
            }])[FEATURE_ORDER]

            # --- predict ---------------------------------------------------
            probability = float(model.predict_proba(X)[0, 1])
            prediction  = int(probability >= THRESHOLD)

            result = {
                "prediction":  prediction,          # 1 = failure, 0 = normal
                "probability": round(probability * 100, 1),
                "threshold":   round(THRESHOLD * 100, 1),
                "model_name":  model_info["best_model"],
            }

        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        result=result,
        form_values=form_values,
        type_values=TYPE_VALUES,
        error=error,
    )


if __name__ == "__main__":
    print(f"Model loaded : {model_info['best_model']}")
    print(f"Threshold    : {THRESHOLD}")
    print("Starting Flask — open http://127.0.0.1:5000")
    app.run(debug=True)
