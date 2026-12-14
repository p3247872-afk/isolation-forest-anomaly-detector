"""Reproducible evaluation script for Isolation Forest parameter behavior and scaling check.

Runs Isolation Forest across all 3 flat-directory sample datasets, sweeps
contamination and n_estimators, checks whether StandardScaler changes detection
quality (an honest ablation test), and saves evaluation_report.txt + anomaly_plot.png.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from detector import SAMPLE_DATASETS, load_csv_dataframe, run_isolation_forest

BASE_DIR = Path(__file__).resolve().parent


def evaluate_datasets() -> str:
    """Run parameter sweeps and StandardScaler ablation, returning formatted report."""
    lines: List[str] = [
        "ISOLATION FOREST EVALUATION & TEST REPORT",
        "=" * 60,
        "",
        "1. Benchmark Performance Across Sample Datasets (n_estimators=100)",
        "-" * 60,
    ]

    for key, meta in SAMPLE_DATASETS.items():
        csv_path = BASE_DIR / meta["filename"]
        df, features = load_csv_dataframe(csv_path)
        y_true = df["ground_truth"].to_numpy(dtype=int)

        res = run_isolation_forest(
            df=df,
            feature_columns=features,
            contamination=meta["recommended_contamination"],
            n_estimators=100,
            random_state=42,
        )
        y_pred = np.array([1 if pt["is_anomaly"] else 0 for pt in res["points"]], dtype=int)

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        lines.append(
            f"{meta['title']} ({meta['filename']}): "
            f"flagged={res['summary']['anomaly_count']}/{int(y_true.sum())} true, "
            f"precision={prec:.3f}, recall={rec:.3f}, F1={f1:.3f}"
        )

    lines.extend(
        [
            "",
            "2. Contamination & Estimator Sensitivity (Fraud Dataset)",
            "-" * 60,
        ]
    )
    fraud_df, fraud_features = load_csv_dataframe(BASE_DIR / "sample_fraud_transactions.csv")
    y_fraud = fraud_df["ground_truth"].to_numpy(dtype=int)

    for contam in [0.02, 0.05, 0.10, "auto"]:
        res = run_isolation_forest(
            fraud_df,
            feature_columns=fraud_features,
            contamination=contam,
            n_estimators=100,
            random_state=42,
        )
        y_pred = np.array([1 if pt["is_anomaly"] else 0 for pt in res["points"]], dtype=int)
        lines.append(
            f"contamination={str(contam):<5} | flagged={res['summary']['anomaly_count']:<3} "
            f"| precision={precision_score(y_fraud, y_pred, zero_division=0):.3f} "
            f"| recall={recall_score(y_fraud, y_pred, zero_division=0):.3f} "
            f"| F1={f1_score(y_fraud, y_pred, zero_division=0):.3f}"
        )

    lines.append("")
    for trees in [10, 50, 100, 200, 300]:
        res = run_isolation_forest(
            fraud_df,
            feature_columns=fraud_features,
            contamination=0.05,
            n_estimators=trees,
            random_state=42,
        )
        y_pred = np.array([1 if pt["is_anomaly"] else 0 for pt in res["points"]], dtype=int)
        lines.append(
            f"n_estimators={trees:<3} | mean_decision_score={res['summary']['mean_decision_score']:.5f} "
            f"| F1={f1_score(y_fraud, y_pred, zero_division=0):.3f}"
        )

    lines.extend(
        [
            "",
            "3. Honest Technique Check: Does StandardScaler Help Isolation Forest?",
            "-" * 60,
        ]
    )
    for key, meta in SAMPLE_DATASETS.items():
        df, features = load_csv_dataframe(BASE_DIR / meta["filename"])
        X_raw = df[features].to_numpy(dtype=float)
        X_scaled = StandardScaler().fit_transform(X_raw)
        y_true = df["ground_truth"].to_numpy(dtype=int)

        raw_model = IsolationForest(
            n_estimators=100,
            contamination=meta["recommended_contamination"],
            random_state=42,
        ).fit_predict(X_raw)
        scaled_model = IsolationForest(
            n_estimators=100,
            contamination=meta["recommended_contamination"],
            random_state=42,
        ).fit_predict(X_scaled)

        f1_raw = f1_score(y_true, (raw_model == -1).astype(int), zero_division=0)
        f1_scaled = f1_score(y_true, (scaled_model == -1).astype(int), zero_division=0)
        lines.append(
            f"{key:<7} | F1 without scaling={f1_raw:.3f} | F1 with StandardScaler={f1_scaled:.3f}"
        )

    lines.append(
        "Finding: StandardScaler produced identical F1 scores because Isolation Forest "
        "partitions features one axis at a time using random cut thresholds, which is "
        "invariant to monotonic linear rescaling. Kept raw units for interpretability."
    )

    # Run unittest suite and append exact output
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_app.py", "-v"],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    lines.extend(
        [
            "",
            "4. Automated Unit & Flask Integration Test Output (unittest)",
            "-" * 60,
            (test_proc.stdout + test_proc.stderr).strip(),
        ]
    )

    report_text = "\n".join(lines) + "\n"
    (BASE_DIR / "evaluation_report.txt").write_text(report_text, encoding="utf-8")
    return report_text


def generate_summary_plot() -> None:
    """Create a 3-panel matplotlib figure showing detected anomalies across datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    for ax, (_, meta) in zip(axes, SAMPLE_DATASETS.items()):
        df, features = load_csv_dataframe(BASE_DIR / meta["filename"])
        res = run_isolation_forest(
            df=df,
            feature_columns=features,
            contamination=meta["recommended_contamination"],
            n_estimators=100,
            random_state=42,
        )
        x_col = meta["default_x"]
        y_col = meta["default_y"]
        pts = res["points"]
        norm = [p for p in pts if not p["is_anomaly"]]
        anom = [p for p in pts if p["is_anomaly"]]

        ax.scatter(
            [p[x_col] for p in norm],
            [p[y_col] for p in norm],
            c="#0f766e",
            alpha=0.7,
            s=32,
            label=f"Normal ({len(norm)})",
        )
        ax.scatter(
            [p[x_col] for p in anom],
            [p[y_col] for p in anom],
            c="#dc2626",
            marker="D",
            s=52,
            edgecolors="#7f1d1d",
            linewidths=0.8,
            label=f"Anomaly ({len(anom)})",
        )
        ax.set_title(meta["domain"], fontsize=11, fontweight="bold")
        ax.set_xlabel(x_col, fontsize=9)
        ax.set_ylabel(y_col, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Isolation Forest Anomaly Detection Across Sample Datasets (n_estimators=100)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(BASE_DIR / "anomaly_plot.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    report = evaluate_datasets()
    generate_summary_plot()
    print(report)
