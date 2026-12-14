"""Flask web service for the Interactive Isolation Forest Anomaly Detection System.

Configured for a completely flat directory layout (no templates/ or static/ folders)
and ready for cloud deployment via Gunicorn and the PORT environment variable.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
import sklearn
from flask import Flask, Response, jsonify, request, send_from_directory

from detector import (
    SAMPLE_DATASETS,
    get_sample_dataset_path,
    list_sample_datasets,
    load_csv_dataframe,
    run_isolation_forest,
)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR),
    static_folder=str(BASE_DIR),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB CSV limit


def _parse_feature_list(raw_features: Optional[str]) -> Optional[List[str]]:
    """Parse optional comma-separated or JSON-encoded feature list."""
    if not raw_features:
        return None
    text = raw_features.strip()
    if not text:
        return None
    if text.startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


def _resolve_dataframe_from_request() -> Tuple[pd.DataFrame, Optional[str]]:
    """Load dataset from uploaded CSV file or sample dataset key."""
    uploaded_file = request.files.get("file")
    if uploaded_file and uploaded_file.filename:
        if not uploaded_file.filename.lower().endswith(".csv"):
            raise ValueError("Only .csv files are supported for upload.")
        df, _ = load_csv_dataframe(uploaded_file.read())
        return df, None

    dataset_key = request.form.get("dataset")
    if not dataset_key and request.is_json:
        payload = request.get_json(silent=True) or {}
        dataset_key = payload.get("dataset")

    if dataset_key:
        sample_path = get_sample_dataset_path(str(dataset_key), base_dir=BASE_DIR)
        df, _ = load_csv_dataframe(sample_path)
        return df, str(dataset_key).strip().lower()

    raise ValueError("Provide either a CSV file ('file') or a sample 'dataset' key.")


def _extract_model_params() -> Tuple[Union[str, float], int, Optional[List[str]]]:
    """Read contamination, n_estimators, and optional features from form or JSON."""
    payload = request.get_json(silent=True) if request.is_json else {}
    payload = payload or {}

    contamination = request.form.get(
        "contamination", payload.get("contamination", "0.05")
    )
    n_estimators_raw = request.form.get(
        "n_estimators", payload.get("n_estimators", 100)
    )
    raw_features = request.form.get("features")
    if raw_features is None and "features" in payload:
        features_val = payload.get("features")
        if isinstance(features_val, list):
            features = [str(f).strip() for f in features_val if str(f).strip()]
        else:
            features = _parse_feature_list(str(features_val or ""))
    else:
        features = _parse_feature_list(raw_features)

    try:
        n_estimators = int(n_estimators_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_estimators must be a valid integer.") from exc

    return contamination, n_estimators, features


@app.route("/", methods=["GET"])
def index() -> Response:
    """Serve the flat-directory Plotly.js front-end interface."""
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/api/health", methods=["GET"])
def health_check() -> Response:
    """Return service health and environment metadata for cloud monitoring."""
    return jsonify(
        {
            "status": "ok",
            "algorithm": "IsolationForest",
            "scikit_learn_version": sklearn.__version__,
            "sample_count": len(list_sample_datasets(BASE_DIR)),
        }
    )


@app.route("/api/examples", methods=["GET"])
def get_examples() -> Response:
    """Return metadata for built-in example datasets."""
    return jsonify({"datasets": list_sample_datasets(BASE_DIR)})


@app.route("/api/example/<dataset_key>", methods=["GET"])
def download_example_csv(dataset_key: str) -> Response:
    """Download one of the flat-directory sample CSV datasets."""
    try:
        path = get_sample_dataset_path(dataset_key, base_dir=BASE_DIR)
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 404
    return send_from_directory(str(BASE_DIR), path.name, as_attachment=True)


@app.route("/api/detect", methods=["POST"])
def detect_anomalies() -> Response:
    """Run Isolation Forest on an uploaded CSV or built-in sample dataset."""
    try:
        df, sample_key = _resolve_dataframe_from_request()
        contamination, n_estimators, features = _extract_model_params()
        result = run_isolation_forest(
            df=df,
            feature_columns=features,
            contamination=contamination,
            n_estimators=n_estimators,
        )
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 400

    default_axes = {
        "x": result["feature_columns"][0],
        "y": result["feature_columns"][1],
    }
    if sample_key and sample_key in SAMPLE_DATASETS:
        meta = SAMPLE_DATASETS[sample_key]
        if (
            meta["default_x"] in result["feature_columns"]
            and meta["default_y"] in result["feature_columns"]
        ):
            default_axes = {"x": meta["default_x"], "y": meta["default_y"]}

    result["default_axes"] = default_axes
    result["dataset_key"] = sample_key
    return jsonify(result)


@app.route("/api/export", methods=["POST"])
def export_scored_csv() -> Response:
    """Export the analyzed dataset with anomaly labels and scores as CSV."""
    try:
        df, _ = _resolve_dataframe_from_request()
        contamination, n_estimators, features = _extract_model_params()
        result = run_isolation_forest(
            df=df,
            feature_columns=features,
            contamination=contamination,
            n_estimators=n_estimators,
        )
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 400

    export_df = pd.DataFrame(result["points"])
    csv_buffer = io.StringIO()
    export_df.to_csv(csv_buffer, index=False)

    return Response(
        csv_buffer.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=anomaly_detection_results.csv"
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
