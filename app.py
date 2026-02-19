# app.py
"""
Flask app for House Price Predictor.

- Loads a saved sklearn pipeline from models/model_pipeline.pkl or models/model.pkl
- Exposes:
    GET  /           -> serves templates/index.html (Flask template)
    POST /predict    -> expects JSON with keys: bhk, sqft, balcony, no_of_rooms, location, floor_type
    GET  /sample_predictions -> returns JSON array of sample predictions (from data CSV)
    GET  /_health    -> quick health check
"""

import os
import traceback
from pathlib import Path
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATHS = [
    MODEL_DIR / "model_pipeline.pkl",
    MODEL_DIR / "model.pkl",
    MODEL_DIR / "model_pipeline.joblib",
    MODEL_DIR / "pipeline.pkl"
]
DATA_PATH = BASE_DIR / "data" / "house_data_1500_with_mangalore.csv"

# create app: ensure template & static folder default to project structure
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))

# try to load model from several candidate paths
model = None
loaded_from = None
for p in MODEL_PATHS:
    if p.exists():
        try:
            model = joblib.load(p)
            loaded_from = p
            print(f"[app] Loaded model pipeline from: {p}")
            break
        except Exception as e:
            print(f"[app] Failed to load model from {p}: {e}")
            traceback.print_exc()

if model is None:
    print("[app] WARNING: No trained model found. Run train.py first to create a model under models/")

@app.route("/")
def index():
    # serve index.html from templates/
    return render_template("index.html")


@app.route("/_health")
def health():
    return "<html><body><h3>Flask running — health OK</h3></body></html>"


def parse_predict_json(payload):
    """
    Validate and parse incoming JSON payload to a numpy array shape (1, n_features)
    Expected keys: bhk, sqft, balcony, no_of_rooms, location, floor_type
    Returns (X_row, metadata) or raises ValueError
    """
    required = ["bhk", "sqft", "balcony", "no_of_rooms", "location", "floor_type"]
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"Missing keys in JSON: {missing}")

    # convert numeric fields
    try:
        bhk = int(payload["bhk"])
        sqft = float(payload["sqft"])
        balcony = int(payload["balcony"])
        no_of_rooms = int(payload["no_of_rooms"])
    except Exception as e:
        raise ValueError(f"Numeric conversion error: {e}")

    location = str(payload["location"])
    floor_type = str(payload["floor_type"])

    # Build a single-row DataFrame (keeps column ordering stable)
    X_row = pd.DataFrame([{
        "bhk": bhk,
        "sqft": sqft,
        "balcony": balcony,
        "no_of_rooms": no_of_rooms,
        "location": location,
        "floor_type": floor_type
    }])
    meta = {"bhk": bhk, "sqft": sqft, "balcony": balcony, "no_of_rooms": no_of_rooms, "location": location, "floor_type": floor_type}
    return X_row, meta


@app.route("/predict", methods=["POST"])
def predict():
    # log incoming JSON for debugging
    payload = None
    try:
        payload = request.get_json(force=True)
    except Exception as e:
        # invalid JSON or no JSON
        err = f"Invalid JSON payload: {e}"
        print("[/predict] " + err)
        return jsonify({"error": err}), 400

    print("[/predict] Received JSON:", payload)

    if model is None:
        return jsonify({"error": "Model not loaded on server. Run train.py to train and save a model."}), 500

    try:
        X_row, meta = parse_predict_json(payload)
    except ValueError as ve:
        err = str(ve)
        print("[/predict] Validation error:", err)
        return jsonify({"error": err}), 400
    except Exception as e:
        print("[/predict] Unexpected parse error:", e)
        traceback.print_exc()
        return jsonify({"error": "Unexpected parse error: " + str(e)}), 400

    try:
        # Model expects a DataFrame or array depending how pipeline was built
        pred = model.predict(X_row)
        # ensure single scalar
        pred_value = float(pred[0]) if hasattr(pred, "__len__") else float(pred)
        print(f"[/predict] Prediction for {meta} -> {pred_value}")
        return jsonify({"predicted_price": pred_value})
    except Exception as e:
        # Model prediction error (e.g., mismatch of feature names)
        tb = traceback.format_exc()
        print("[/predict] Prediction failed:", e)
        print(tb)
        return jsonify({"error": "Prediction failed on server: " + str(e), "trace": tb}), 400


@app.route("/sample_predictions")
def sample_predictions():
    """
    Return a small list of sample rows from the CSV with predicted price if model loaded.
    This endpoint is used to build the sample bar chart on the client.
    """
    if not DATA_PATH.exists():
        return jsonify([])

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        print("[/sample_predictions] Failed to read CSV:", e)
        return jsonify([])

    # take first N rows or sample
    sample = df.head(200).copy()

    # If model loaded, add predictions
    if model is not None:
        try:
            X_for_pred = sample[["bhk", "sqft", "balcony", "no_of_rooms", "location", "floor_type"]]
            preds = model.predict(X_for_pred)
            sample["predicted"] = preds
        except Exception as e:
            print("[/sample_predictions] Prediction error:", e)
            # include error message but still return sample without predicted column
            sample["predicted"] = None

    # convert to records and return as JSON
    records = sample.to_dict(orient="records")
    return jsonify(records)


if __name__ == "__main__":
    # Run on 127.0.0.1:5000 for local dev
    app.run(host="127.0.0.1", port=5000, debug=True)
