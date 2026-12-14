"""Core Isolation Forest anomaly detection module.

Provides CSV validation, numeric feature extraction, parameter validation,
and scikit-learn Isolation Forest scoring with interpretable outputs.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SAMPLE_DATASETS: Dict[str, Dict[str, Any]] = {
    "fraud": {
        "key": "fraud",
        "filename": "sample_fraud_transactions.csv",
        "title": "Credit Card Fraud Transactions",
        "domain": "Fraud Detection",
        "description": (
            "200 simulated card transactions tracking amount, time since last "
            "transaction, daily velocity, and merchant risk index."
        ),
        "default_x": "amount_usd",
        "default_y": "tx_velocity_24h",
        "recommended_contamination": 0.05,
    },
    "network": {
        "key": "network",
        "filename": "sample_network_traffic.csv",
        "title": "Network Intrusion Telemetry",
        "domain": "Network Security",
        "description": (
            "200 network flow records with packet bytes, requests per minute, "
            "connection duration, and failed auth attempts."
        ),
        "default_x": "requests_per_min",
        "default_y": "packet_bytes_avg",
        "recommended_contamination": 0.06,
    },
    "sensor": {
        "key": "sensor",
        "filename": "sample_sensor_quality.csv",
        "title": "Industrial Turbine Sensor Logs",
        "domain": "Quality Control",
        "description": (
            "200 manufacturing sensor snapshots measuring core temperature, "
            "vibration amplitude, line pressure, and rotor RPM."
        ),
        "default_x": "temperature_c",
        "default_y": "vibration_mm_s",
        "recommended_contamination": 0.04,
    },
}

MIN_ROWS = 10
MIN_NUMERIC_FEATURES = 2
MIN_ESTIMATORS = 10
MAX_ESTIMATORS = 500
MAX_CONTAMINATION = 0.5


def validate_parameters(
    contamination: Union[str, float] = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Tuple[Union[str, float], int, int]:
    """Validate and normalize Isolation Forest hyperparameters."""
    if isinstance(contamination, str):
        cleaned = contamination.strip().lower()
        if cleaned == "auto":
            parsed_contamination: Union[str, float] = "auto"
        else:
            try:
                parsed_contamination = float(cleaned)
            except ValueError as exc:
                raise ValueError(
                    "contamination must be 'auto' or a float in (0.0, 0.5]."
                ) from exc
    else:
        parsed_contamination = float(contamination)

    if isinstance(parsed_contamination, float):
        if not (0.0 < parsed_contamination <= MAX_CONTAMINATION):
            raise ValueError(
                f"contamination must be > 0.0 and <= {MAX_CONTAMINATION}."
            )

    try:
        parsed_estimators = int(n_estimators)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_estimators must be an integer.") from exc

    if not (MIN_ESTIMATORS <= parsed_estimators <= MAX_ESTIMATORS):
        raise ValueError(
            f"n_estimators must be between {MIN_ESTIMATORS} and {MAX_ESTIMATORS}."
        )

    try:
        parsed_seed = int(random_state)
    except (TypeError, ValueError) as exc:
        raise ValueError("random_state must be an integer.") from exc

    return parsed_contamination, parsed_estimators, parsed_seed


def list_sample_datasets(base_dir: Union[str, Path] = ".") -> List[Dict[str, Any]]:
    """Return metadata for available flat-directory sample CSV datasets."""
    root = Path(base_dir)
    items: List[Dict[str, Any]] = []
    for meta in SAMPLE_DATASETS.values():
        path = root / meta["filename"]
        if path.is_file():
            items.append({**meta, "available": True})
    return items


def get_sample_dataset_path(
    dataset_key: str, base_dir: Union[str, Path] = "."
) -> Path:
    """Safely resolve a sample dataset key to its local CSV file path."""
    key = (dataset_key or "").strip().lower()
    if key not in SAMPLE_DATASETS:
        valid_keys = ", ".join(sorted(SAMPLE_DATASETS))
        raise ValueError(
            f"Unknown sample dataset '{dataset_key}'. Choose one of: {valid_keys}."
        )
    path = Path(base_dir) / SAMPLE_DATASETS[key]["filename"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Sample dataset file '{path.name}' is missing in {Path(base_dir)}."
        )
    return path


def load_csv_dataframe(
    source: Union[str, Path, bytes, BinaryIO],
) -> Tuple[pd.DataFrame, List[str]]:
    """Load a CSV source and return cleaned DataFrame and numeric feature names."""
    try:
        if isinstance(source, (str, Path)):
            df = pd.read_csv(source)
        elif isinstance(source, bytes):
            if not source.strip():
                raise ValueError("Uploaded CSV file is empty.")
            df = pd.read_csv(io.BytesIO(source))
        else:
            raw = source.read()
            if isinstance(raw, str):
                raw_bytes = raw.encode("utf-8")
            else:
                raw_bytes = raw
            if not raw_bytes or not raw_bytes.strip():
                raise ValueError("Uploaded CSV file is empty.")
            df = pd.read_csv(io.BytesIO(raw_bytes))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse CSV input: {exc}") from exc

    df.columns = [str(col).strip() for col in df.columns]
    if df.empty:
        raise ValueError("CSV contains headers but zero data rows.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude ground-truth or helper columns if named explicitly as label/target
    feature_cols = [
        col
        for col in numeric_cols
        if col.lower() not in {"is_anomaly", "ground_truth", "true_label"}
    ]
    if len(feature_cols) < MIN_NUMERIC_FEATURES:
        raise ValueError(
            f"Dataset must include at least {MIN_NUMERIC_FEATURES} numeric "
            f"feature columns. Found: {feature_cols}."
        )

    cleaned = df.dropna(subset=feature_cols, how="all").copy()
    for col in feature_cols:
        if cleaned[col].isna().any():
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)

    cleaned = cleaned.reset_index(drop=True)
    if len(cleaned) < MIN_ROWS:
        raise ValueError(
            f"Dataset must have at least {MIN_ROWS} valid rows after cleaning "
            f"(found {len(cleaned)})."
        )

    return cleaned, feature_cols


def run_isolation_forest(
    df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
    contamination: Union[str, float] = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit IsolationForest and return structured scores, labels, and summary."""
    parsed_contam, parsed_trees, parsed_seed = validate_parameters(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    available_numeric = [
        col
        for col in df.select_dtypes(include=[np.number]).columns.tolist()
        if col.lower() not in {"is_anomaly", "ground_truth", "true_label"}
    ]

    if feature_columns:
        selected = [col for col in feature_columns if col in available_numeric]
        if len(selected) < MIN_NUMERIC_FEATURES:
            raise ValueError(
                f"At least {MIN_NUMERIC_FEATURES} valid numeric features are required."
            )
    else:
        selected = available_numeric

    if len(selected) < MIN_NUMERIC_FEATURES:
        raise ValueError(
            f"At least {MIN_NUMERIC_FEATURES} numeric features are required."
        )

    X = df[selected].to_numpy(dtype=float)
    model = IsolationForest(
        n_estimators=parsed_trees,
        contamination=parsed_contam,
        random_state=parsed_seed,
        n_jobs=1,
    )
    labels = model.fit_predict(X)
    decision_scores = model.decision_function(X)
    raw_scores = model.score_samples(X)

    # Convert decision_function into intuitive [0, 1] severity where higher = more anomalous
    min_score = float(np.min(decision_scores))
    max_score = float(np.max(decision_scores))
    if np.isclose(max_score, min_score):
        severity_scores = np.zeros_like(decision_scores, dtype=float)
    else:
        severity_scores = (max_score - decision_scores) / (max_score - min_score)

    is_anomaly_mask = labels == -1
    anomaly_count = int(np.sum(is_anomaly_mask))
    total_points = int(len(df))
    normal_count = total_points - anomaly_count

    records: List[Dict[str, Any]] = []
    for idx in range(total_points):
        row_payload: Dict[str, Any] = {
            "row_index": idx + 1,
            "label": int(labels[idx]),
            "status": "Anomaly" if labels[idx] == -1 else "Normal",
            "is_anomaly": bool(labels[idx] == -1),
            "decision_score": round(float(decision_scores[idx]), 6),
            "raw_score": round(float(raw_scores[idx]), 6),
            "severity_score": round(float(severity_scores[idx]), 4),
        }
        for col in df.columns:
            val = df.iloc[idx][col]
            if pd.isna(val):
                row_payload[col] = None
            elif isinstance(val, (np.integer, int)):
                row_payload[col] = int(val)
            elif isinstance(val, (np.floating, float)):
                row_payload[col] = round(float(val), 4)
            else:
                row_payload[col] = str(val)
        records.append(row_payload)

    top_anomalies = sorted(
        [rec for rec in records if rec["is_anomaly"]],
        key=lambda item: item["decision_score"],
    )[:15]

    return {
        "summary": {
            "total_points": total_points,
            "anomaly_count": anomaly_count,
            "normal_count": normal_count,
            "anomaly_rate_pct": round((anomaly_count / total_points) * 100.0, 2),
            "contamination": parsed_contam,
            "n_estimators": parsed_trees,
            "min_decision_score": round(min_score, 6),
            "max_decision_score": round(max_score, 6),
            "mean_decision_score": round(float(np.mean(decision_scores)), 6),
        },
        "feature_columns": selected,
        "all_columns": df.columns.tolist(),
        "points": records,
        "top_anomalies": top_anomalies,
    }
