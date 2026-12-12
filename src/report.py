"""Academic research report and demonstration guide generator using real computed results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import METRICS_DIR, MODELS_DIR, REPORTS_DIR


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            elif isinstance(v, int):
                vals.append(f"{v:,}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_reports(
    metrics_dir: Path = METRICS_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    """Generate academic_research_report.md and demonstration_guide.md purely from observed outputs."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((metrics_dir / "full_dataset_summary.json").read_text())
    meta = json.loads((models_dir / "model_metadata.json").read_text())
    exp_ab = pd.read_csv(metrics_dir / "exp_a_random_vs_exp_b_chronological.csv")
    exp_c = pd.read_csv(metrics_dir / "exp_c_temporal_windows.csv")
    win_drift = pd.read_csv(metrics_dir / "exp_d_window_drift_summary.csv")
    exp_e = pd.read_csv(metrics_dir / "exp_e_retraining_overall.csv")
    shap_imp = pd.read_csv(metrics_dir / "shap_global_importance.csv")
    feat_comp = pd.read_csv(metrics_dir / "feature_set_comparison.csv")

    best_model = meta["best_chronological_model"]
    test_ab = exp_ab[exp_ab["split"] == "Test"]
    rand_best = test_ab[(test_ab["experiment"] == "A_Random") & (test_ab["model"] == best_model)].iloc[0]
    chr_best = test_ab[(test_ab["experiment"] == "B_Chronological") & (test_ab["model"] == best_model)].iloc[0]

    ab_table = _df_to_md(
        test_ab[["experiment", "model", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr"]]
    )
    c_best_table = _df_to_md(
        exp_c[exp_c["model"] == best_model][
            ["window", "total_count", "positive_count", "positive_rate_pct", "pr_auc", "roc_auc", "precision", "recall", "f1"]
        ]
    )
    drift_table = _df_to_md(
        win_drift[
            ["window", "window_tx_count", "window_positive_rate_pct", "mean_psi", "max_psi", "num_significant_psi_features"]
        ]
    )
    e_table = _df_to_md(
        exp_e[
            ["strategy", "train_rows", "train_positives", "pr_auc", "roc_auc", "precision", "recall", "f1"]
        ]
    )
    shap_table = _df_to_md(shap_imp.head(10))
    feat_table = _df_to_md(
        feat_comp[["feature_set", "split", "pr_auc", "roc_auc", "precision", "recall", "f1"]]
    )

    report_md = f"""# Time-Aware Fraud Prediction: Academic Research Report

## 1. Research Question

> *"How does temporal variation in transaction behavior affect the predictive performance and generalization of machine learning models for online transaction fraud detection?"*

## 2. Dataset Provenance & Scale

- **Dataset:** {summary['dataset_name']}
- **Provenance Note:** {summary['dataset_source_note']}
- **Total Records Analyzed:** `{summary['total_transactions']:,}`
- **Genuine Transactions (`0`):** `{summary['genuine_transactions']:,}`
- **Illicit / Laundering Transactions (`1`):** `{summary['laundering_transactions']:,}` (`{summary['laundering_rate_pct']:.4f}%` base rate)
- **Observed Timestamp Range:** `{summary['timestamp_min']}` to `{summary['timestamp_max']}` (`{summary['num_days']}` days)
- **Missingness:** `Amount Received` had `{summary['missing_counts']['Amount Received']:,}` missing entries (`(null)`); `Amount Paid` had `{summary['missing_counts']['Amount Paid']:,}` missing entries; all other raw columns had `0` missing entries.

## 3. Leakage-Safe Experimental Methodology

1. **Global Chronological Ordering:** The raw archive was not monotonically ordered by timestamp; all 45.4M records were sorted chronologically into 31 daily Parquet partitions before feature extraction.
2. **Causal Historical Features:** Prior account/bank transaction counts, prior average amounts, and inter-transaction times were computed strictly from past observations (`t' < t`) across the full 45.4M-transaction stream, followed by a deterministic 10% chronological sample (`{meta['train_rows'] + meta['val_rows'] + meta['test_rows']:,}` rows) preserving daily class priors.
3. **Strict Temporal Split:**
   - **Training (`≤ {meta['train_end_day']}`):** `{meta['train_rows']:,}` rows
   - **Validation (`2019-01-22` – `{meta['val_end_day']}`):** `{meta['val_rows']:,}` rows (used for hyperparameter & decision-threshold selection)
   - **Held-Out Test (`2019-01-27` – `2019-01-31`):** `{meta['test_rows']:,}` rows (5 sequential daily test windows)

## 4. Feature Set Comparison (Baseline vs. Enhanced)

{feat_table}

## 5. Experiments A & B: Random Split vs. Chronological Split

{ab_table}

For the validation-selected best model (**{best_model}**), Random Split achieved Test PR-AUC = `{rand_best['pr_auc']:.4f}` (ROC-AUC = `{rand_best['roc_auc']:.4f}`), compared to Chronological Test PR-AUC = `{chr_best['pr_auc']:.4f}` (ROC-AUC = `{chr_best['roc_auc']:.4f}`).

## 6. Experiment C: Sequential Temporal Window Performance ({best_model})

{c_best_table}

## 7. Experiment D: Statistical Drift Detection (PSI, KS & Chi-Squared)

{drift_table}

Feature drift (covariate shift via PSI / KS / Chi-squared) and label base-rate shifts (`window_positive_rate_pct`) are reported separately from predictive metric variation across windows.

## 8. Experiment E: Periodic Model Retraining (Future Period Jan 29 – Jan 31)

{e_table}

## 9. Explainable AI (SHAP Global Feature Importance — Top 10)

{shap_table}

*Note: SHAP values capture statistical contributions learned by the predictive model and do not imply causal mechanisms.*

## 10. Limitations & Future Work

- The evaluated dataset is a 31-day synthetic virtual-world AML benchmark rather than multi-year production card-present/card-not-present logs.
- Interactive manual scoring uses an explicit 9-field transaction-level schema so single-row inference does not rely on unavailable historical account lookup stores; deploying full causal features online requires a low-latency streaming feature store (e.g., Redis/Feast).
- **Disclaimer:** This application is an academic research prototype and must not be used as the sole basis for real financial decisions.
"""

    report_path = reports_dir / "academic_research_report.md"
    report_path.write_text(report_md)

    demo_md = f"""# Project Demonstration Guide

## 1. Local Launch

```bash
source .venv/bin/activate
# On macOS without Homebrew libomp:
export DYLD_LIBRARY_PATH="$(pwd)/.venv/lib/python3.14/site-packages/sklearn/.dylibs"
streamlit run app/app.py
```

## 2. Live Walkthrough Sequence

1. **Executive Overview (`app.py`):** Show `45,406,931` total records, `0.1221%` laundering base rate, and best chronological model (**{best_model}**).
2. **Page 1 — Data Overview:** Highlight the Jan 31 end-of-month transaction spike (`12.96M` rows in one day) and `(null)` missing-value handling.
3. **Page 2 — Fraud Analysis:** Contrast high-risk channels (`ACH`, `Cash`) against `Reinvestment` (`0` positives).
4. **Page 3 — Model Performance:** Walk through PR-AUC vs. Accuracy under class imbalance, inspect the confusion matrix, and review SHAP global drivers.
5. **Page 4 — Temporal Analysis:** Contrast Random Split (Exp A) vs. Chronological Split (Exp B), sequential test days (Exp C), and Retraining (Exp E).
6. **Page 5 — Drift Detection:** Show PSI/KS shifts on Jan 31 alongside label base-rate shift and model metrics.
7. **Page 6 — Fraud Prediction:** Score a cross-currency `ACH` transaction live to view predicted risk probability, class, risk badge, and SHAP local explanation, or upload `app/assets/sample_batch_template.csv` for batch scoring.
"""
    demo_path = reports_dir / "demonstration_guide.md"
    demo_path.write_text(demo_md)
    return report_path, demo_path


if __name__ == "__main__":
    rp, dp = generate_reports()
    print(f"Generated:\n  - {rp}\n  - {dp}")
