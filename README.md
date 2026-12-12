# TimeAwareFraudPrediction
Can a fraud prediction model remain reliable when transaction behavior changes over time
# Time-Aware Fraud Prediction

**A Machine Learning Framework for Online Transaction Illicit-Activity Detection Under Changing Transaction Patterns**

[![Tests](https://img.shields.io/badge/pytest-12%20passed-10B981)]()
[![Python](https://img.shields.io/badge/python-3.11%2B-3B82F6)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)]()

## Research Question

> *"How does temporal variation in transaction behavior affect the predictive performance and generalization of machine learning models for online transaction fraud detection?"*

## Dataset Provenance

While the initial template targeted Kaggle's IEEE-CIS Fraud Detection dataset, this implementation uses the **IBM Synthetic AML Dataset (`Dataset_A-45M_Transactions`, Feb 2021)** provided directly by the user (`trans_3000p2_list.txt.bz2`), preserving full transparency and schema consistency:

- **Total Transactions Analyzed:** `45,406,931` (`2019/01/01 00:00` → `2019/01/31 23:59`, `31` days)
- **Genuine (`0`):** `45,351,508` (`99.8779%`)
- **Illicit / Laundering (`1`):** `55,423` (`0.1221%` base rate)
- **Missing Values:** `Amount Received` (`2,912` `(null)` entries), `Amount Paid` (`513` `(null)` entries); `0` missing in all other raw columns.
- **Chronological Note:** The raw archive is not sorted chronologically; the ETL pipeline sorts all `45.4M` rows by timestamp into 31 daily Parquet partitions and computes strictly causal prior-history account/bank features before extracting a deterministic 10% chronological modeling sample (`4,540,694` rows, `5,598` positives).

## Key Experimental Findings (Measured)

| Experiment / Comparison | Key Finding |
| --- | --- |
| **Baseline vs. Enhanced Features (XGBoost)** | Adding strictly causal prior-history features increased Chronological Test PR-AUC from `0.0149` (F1 `0.0412`) to **`0.3005`** (F1 `0.4008`). |
| **Exp A (Random) vs. Exp B (Chronological)** | Random splitting inflated XGBoost Test PR-AUC to `0.3558` vs. `0.3005` chronological (and Random Forest `0.3384` vs. `0.2483`), showing temporal mixing overestimates deployment generalization. |
| **Exp B Model Ranking (Chrono Test)** | **XGBoost** (`PR-AUC 0.3005`, `ROC-AUC 0.9678`, `F1 0.4008`) > Random Forest (`PR-AUC 0.2483`) > Logistic Regression (`PR-AUC 0.2012`) > Decision Tree (`PR-AUC 0.1537`). |
| **Exp C (Sequential Test Windows)** | XGBoost PR-AUC peaked on the Jan 28 spike (`0.3890`, Recall `0.7335`) and dropped to `0.1735` (Recall `0.4359`) during the Jan 31 month-end volume surge (`12.96M` rows, `0.0150%` sample rate). |
| **Exp D (Statistical Drift)** | On Jan 31, mean feature PSI rose to `1.7849` with `14` features exceeding `PSI ≥ 0.25` (vs. `8` on normal days), separating covariate/label shift from model decay. |
| **Exp E (Retraining on Jan 29–31)** | **Rolling 13-day retraining** (`Jan 15–27`) improved future PR-AUC from `0.2457` (static historical) and `0.2737` (expanding) to **`0.3290`** (Recall `0.6161`). |
| **SHAP Global Importance** | Top predictors: `log_from_acct_prior_tx` (`1.1973`), `log_from_acct_secs_since_last` (`0.9509`), `Payment Format_ACH` (`0.9401`), `is_same_bank` (`0.3403`). |

## Project Structure

```text
TimeAwareFraudPrediction/
├── app/
│   ├── app.py                         # Home / Executive Overview
│   ├── pages/
│   │   ├── 1_Data_Overview.py         # Full-dataset stats, preview, missingness
│   │   ├── 2_Fraud_Analysis.py        # Channel, currency, hourly & topology risk
│   │   ├── 3_Model_Performance.py     # Model metrics, confusion matrix & SHAP
│   │   ├── 4_Temporal_Analysis.py     # Exp A/B, Exp C windows, Exp E retraining
│   │   ├── 5_Drift_Detection.py       # Exp D PSI, KS & Chi-squared analysis
│   │   └── 6_Prediction.py            # Single scorer + SHAP & Batch CSV scoring
│   ├── components/                    # Fintech styling & cached loaders
│   └── assets/                        # Preview snippet & batch CSV template
├── data/
│   ├── raw/                           # Excluded from Git (.gitkeep only)
│   └── processed/                     # Excluded from Git (.gitkeep only)
├── notebooks/                         # 01–05 reproducible research notebooks
├── src/                               # ETL, features, preprocessing, train, drift, explain, predict
├── models/                            # Compact trained pipelines (~602 KB total) & metadata
├── outputs/
│   ├── figures/                       # 18 research charts + verified dashboard screenshot
│   ├── metrics/                       # Real computed CSV/JSON results
│   └── reports/                       # Academic research report & demo guide
├── tests/                             # Automated pytest + AppTest suite
├── requirements.txt
└── .streamlit/config.toml
```

## Installation & Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **macOS note:** If system `libomp` (`brew install libomp`) is not installed, set `DYLD_LIBRARY_PATH` to `scikit-learn`'s bundled `libomp.dylib` when running locally:
> ```bash
> export DYLD_LIBRARY_PATH="$(pwd)/.venv/lib/python3.14/site-packages/sklearn/.dylibs"
> ```

## Running the Full Pipeline

1. **Place Dataset:** Put `trans_3000p2_list.txt.bz2` in `data/raw/` and validate:
   ```bash
   python -m src.data_validation
   ```
2. **Streaming ETL & Causal Feature Extraction (45.4M rows):**
   ```bash
   python -m src.etl
   ```
3. **Exploratory Figures, Training & Experiments A–E, SHAP & Reports:**
   ```bash
   python -m src.eda
   python -m src.train
   python -m src.retrain
   python -m src.explain
   python -m src.report
   ```
4. **Run Automated Tests:**
   ```bash
   pytest -v
   ```
5. **Launch Streamlit Dashboard:**
   ```bash
   streamlit run app/app.py
   ```

## Deployment (Streamlit Community Cloud)

- Raw and processed data (`data/raw/*`, `data/processed/*`) are excluded via `.gitignore`.
- Compact trained model pipelines (`models/best_chronological_pipeline.joblib` at `318 KB`, `models/interactive_xgb_pipeline.joblib` at `284 KB`), precomputed metrics (`outputs/metrics/`), and figures (`outputs/figures/`) are self-contained inside the repository for instant cold-start deployment.
- On [share.streamlit.io](https://share.streamlit.io/), connect the GitHub repository, set branch to `main`, and set main file path to `app/app.py`.

## Dashboard Preview

![Batch Prediction Dashboard](outputs/figures/dashboard_batch_prediction.png)

## Academic Disclaimer

This application is an academic research prototype and must not be used as the sole basis for real financial decisions.
