# Interactive Anomaly Detection System Using Isolation Forest

A full-stack, cloud-ready web application built with **Flask**, **scikit-learn**, and **Plotly.js** for real-time unsupervised anomaly detection on tabular CSV datasets. All project files are kept in a single flat directory for straightforward deployment and inspection.

## Requirement-to-Code Mapping

| Assignment Requirement | Implementation File & Location |
| :--- | :--- |
| **Plotly.js scatter plot highlighting anomalies in a distinct color** | `index.html` (`renderPlots` renders normal points in teal `#0f766e` and anomalies in crimson `#dc2626` diamonds, plus a decision-score histogram) |
| **Flask backend accepting CSV uploads & running scikit-learn Isolation Forest** | `app.py` (`detect_anomalies` at `POST /api/detect`, `export_scored_csv` at `POST /api/export`) + `detector.py` (`load_csv_dataframe`, `run_isolation_forest`) |
| **Returns anomaly scores & labels** | `detector.py` (`run_isolation_forest` returns `label` `-1`/`1`, `decision_score`, `raw_score`, and normalized `severity_score`) |
| **Interactive controls for `contamination` and `n_estimators` without page refresh** | `index.html` (range sliders + `"auto"` toggle calling `/api/detect` via `fetch` with 180ms debounce) |
| **Example datasets & clear user instructions** | `sample_fraud_transactions.csv`, `sample_network_traffic.csv`, `sample_sensor_quality.csv` + `index.html` (`1. Quick Instructions` panel & sample selector buttons) |
| **Cloud deployable + README with setup & deployment steps** | `Procfile` (`gunicorn app:app`), `requirements.txt`, `app.py` (`PORT` env binding), and this `README.md` |
| **Automated verification & reproducible results** | `test_app.py` (10 `unittest` cases), `evaluate_model.py`, `evaluation_report.txt`, `anomaly_plot.png` |

## Design Decisions & Honest Findings

1. **Flat-Directory Flask Configuration**: Standard Flask projects nest HTML inside `templates/`. To keep every deliverable file in one directory with zero subfolders, `app.py` sets `Flask(__name__, template_folder=str(BASE_DIR), static_folder=str(BASE_DIR))` and serves `index.html` directly.
2. **Unsupervised Feature Filtering & Safe Imputation**: In `detector.py`, `load_csv_dataframe` strips whitespace from headers, drops rows where all numeric columns are empty, median-imputes partial missing values, and excludes evaluation-only columns (`ground_truth`, `is_anomaly`, `true_label`) so `IsolationForest` remains strictly unsupervised.
3. **Why `StandardScaler` Was Not Applied (Empirical Check)**: We tested whether standardizing features with `StandardScaler` improved Isolation Forest F1 across all three sample datasets (`evaluate_model.py`). Both raw and scaled pipelines achieved identical F1 (`1.000` on fraud, network, and sensor). Because Isolation Forest selects random split thresholds along individual feature axes, it is invariant to monotonic linear scaling—so keeping original units preserves interpretability in hover tooltips without sacrificing accuracy.
4. **Effect of `contamination` vs. `auto`**: On the 200-row fraud dataset (10 true outliers), `contamination=0.05` achieved `F1=1.000` (`precision=1.000`, `recall=1.000`), whereas `contamination="auto"` flagged 30 points (`F1=0.500`, `precision=0.333`) and `n_estimators=50` dropped to `F1=0.900` before stabilizing at `100+` trees. This demonstrates why interactive parameter tuning matters for domain stakeholders.

## Local Setup & Running the App

```bash
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Running Tests & Evaluation

```bash
# Run all 10 unit and Flask integration tests
python -m unittest test_app.py -v

# Regenerate evaluation_report.txt and anomaly_plot.png
python evaluate_model.py
```

## Cloud Deployment Steps (Render / Railway / Heroku)

1. Push all flat files to a public GitHub repository.
2. Create a new **Web Service** on Render or Railway connected to the repository.
3. Set the **Build Command** to:
   ```bash
   pip install -r requirements.txt
   ```
4. Set the **Start Command** to (also declared in `Procfile`):
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4
   ```
5. Deploy and verify `GET /api/health` returns `{"status": "ok"}`.

## Included Outputs (No Setup Required to Inspect)

- `evaluation_report.txt` — Real benchmark metrics, hyperparameter sweep (`contamination` & `n_estimators`), `StandardScaler` ablation, and full `unittest` pass log.
- `anomaly_plot.png` — Multi-panel scatter plot generated from `evaluate_model.py` across Fraud, Network, and Sensor datasets.
