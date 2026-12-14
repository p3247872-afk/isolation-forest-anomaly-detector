"""Unit and integration tests for detector.py and app.py using stdlib unittest."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path

from app import app
from detector import (
    load_csv_dataframe,
    run_isolation_forest,
    validate_parameters,
)

BASE_DIR = Path(__file__).resolve().parent


class TestDetectorModule(unittest.TestCase):
    """Tests for CSV loading, parameter validation, and Isolation Forest scoring."""

    def test_validate_parameters_valid_inputs(self) -> None:
        contam, trees, seed = validate_parameters("0.1", 150, 7)
        self.assertAlmostEqual(contam, 0.1)
        self.assertEqual(trees, 150)
        self.assertEqual(seed, 7)

        auto_contam, _, _ = validate_parameters("auto", 50)
        self.assertEqual(auto_contam, "auto")

    def test_validate_parameters_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            validate_parameters(0.0, 100)
        with self.assertRaises(ValueError):
            validate_parameters(0.75, 100)
        with self.assertRaises(ValueError):
            validate_parameters(0.05, 5)
        with self.assertRaises(ValueError):
            validate_parameters(0.05, 900)

    def test_load_csv_rejects_empty_and_insufficient_columns(self) -> None:
        with self.assertRaises(ValueError):
            load_csv_dataframe(b"")

        one_col_csv = b"a,label\n1,x\n2,y\n3,z\n4,w\n5,a\n6,b\n7,c\n8,d\n9,e\n10,f\n"
        with self.assertRaises(ValueError):
            load_csv_dataframe(one_col_csv)

    def test_load_csv_imputes_partial_missing_values(self) -> None:
        rows = ["f1,f2"]
        for i in range(12):
            val2 = "" if i == 3 else str(i * 2.0)
            rows.append(f"{float(i)},{val2}")
        csv_bytes = "\n".join(rows).encode("utf-8")
        df, features = load_csv_dataframe(csv_bytes)
        self.assertEqual(features, ["f1", "f2"])
        self.assertEqual(len(df), 12)
        self.assertFalse(df["f2"].isna().any())

    def test_run_isolation_forest_outputs_expected_structure(self) -> None:
        df, features = load_csv_dataframe(BASE_DIR / "sample_fraud_transactions.csv")
        result = run_isolation_forest(
            df=df,
            feature_columns=features,
            contamination=0.05,
            n_estimators=100,
        )
        summary = result["summary"]
        self.assertEqual(summary["total_points"], 200)
        self.assertEqual(summary["anomaly_count"], 10)
        self.assertEqual(summary["normal_count"], 190)
        self.assertEqual(len(result["points"]), 200)
        for pt in result["points"]:
            self.assertIn(pt["label"], (-1, 1))
            self.assertGreaterEqual(pt["severity_score"], 0.0)
            self.assertLessEqual(pt["severity_score"], 1.0)


class TestFlaskEndpoints(unittest.TestCase):
    """Integration tests for Flask HTTP routes without starting an external server."""

    def setUp(self) -> None:
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_index_and_health_endpoints(self) -> None:
        index_resp = self.client.get("/")
        self.assertEqual(index_resp.status_code, 200)
        self.assertIn(b"Plotly", index_resp.data)
        index_resp.close()

        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        payload = health_resp.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["algorithm"], "IsolationForest")
        self.assertEqual(payload["sample_count"], 3)

    def test_examples_and_sample_download(self) -> None:
        examples_resp = self.client.get("/api/examples")
        self.assertEqual(examples_resp.status_code, 200)
        datasets = examples_resp.get_json()["datasets"]
        self.assertEqual(len(datasets), 3)

        csv_resp = self.client.get("/api/example/network")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn(b"requests_per_min", csv_resp.data)
        csv_resp.close()

        bad_resp = self.client.get("/api/example/does_not_exist")
        self.assertEqual(bad_resp.status_code, 404)

    def test_detect_with_sample_and_dynamic_parameters(self) -> None:
        resp_low = self.client.post(
            "/api/detect",
            data={"dataset": "sensor", "contamination": "0.04", "n_estimators": "50"},
        )
        self.assertEqual(resp_low.status_code, 200)
        data_low = resp_low.get_json()
        self.assertEqual(data_low["summary"]["anomaly_count"], 8)

        resp_high = self.client.post(
            "/api/detect",
            data={"dataset": "sensor", "contamination": "0.15", "n_estimators": "150"},
        )
        self.assertEqual(resp_high.status_code, 200)
        data_high = resp_high.get_json()
        self.assertEqual(data_high["summary"]["anomaly_count"], 30)

    def test_detect_with_csv_upload_and_export(self) -> None:
        csv_lines = ["x_val,y_val"]
        for i in range(25):
            if i == 24:
                csv_lines.append("950.0,980.0")
            else:
                csv_lines.append(f"{10.0 + i * 0.2},{20.0 + i * 0.1}")
        raw_bytes = "\n".join(csv_lines).encode("utf-8")

        resp = self.client.post(
            "/api/detect",
            data={
                "file": (io.BytesIO(raw_bytes), "custom_test.csv"),
                "contamination": "0.05",
                "n_estimators": "100",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["summary"]["total_points"], 25)
        self.assertGreaterEqual(payload["summary"]["anomaly_count"], 1)
        top_row = payload["top_anomalies"][0]
        self.assertEqual(top_row["row_index"], 25)

        export_resp = self.client.post(
            "/api/export",
            data={"dataset": "fraud", "contamination": "0.05", "n_estimators": "100"},
        )
        self.assertEqual(export_resp.status_code, 200)
        self.assertIn("text/csv", export_resp.content_type)
        self.assertIn(b"decision_score", export_resp.data)

    def test_detect_rejects_bad_requests(self) -> None:
        missing_resp = self.client.post("/api/detect", data={"contamination": "0.05"})
        self.assertEqual(missing_resp.status_code, 400)

        bad_ext_resp = self.client.post(
            "/api/detect",
            data={
                "file": (io.BytesIO(b"hello"), "not_a_csv.txt"),
                "contamination": "0.05",
                "n_estimators": "100",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext_resp.status_code, 400)

        bad_contam_resp = self.client.post(
            "/api/detect",
            data=json.dumps({"dataset": "fraud", "contamination": 0.9, "n_estimators": 100}),
            content_type="application/json",
        )
        self.assertEqual(bad_contam_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
