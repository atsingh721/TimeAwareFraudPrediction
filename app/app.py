"""Main Streamlit entry point: Executive Overview & Research Framework."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from components.data_access import (
    load_csv_metric,
    load_json_metric,
    load_model_metadata,
)
from components.ui import (
    inject_fintech_theme,
    render_disclaimer,
    render_kpi_card,
    render_section_banner,
)

st.set_page_config(
    page_title="Time-Aware Fraud Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_fintech_theme()

st.title("Time-Aware Fraud & AML Prediction")
st.caption(
    "A Machine Learning Framework for Online Transaction Illicit-Activity Detection Under Changing Transaction Patterns"
)

render_section_banner(
    "Core Research Question",
    "\"How does temporal variation in transaction behavior affect the predictive performance and "
    "generalization of machine learning models for online transaction fraud detection?\"",
)

summary = load_json_metric("full_dataset_summary.json")
meta = load_model_metadata()
exp_ab = load_csv_metric("exp_a_random_vs_exp_b_chronological.csv")

if summary is None or meta is None:
    st.warning(
        "Processed dataset metrics or trained model artifacts are not available yet. "
        "Run `python -m src.etl` and `python -m src.train` to populate real results."
    )
    st.stop()

# Top KPI Strip (100% real calculated numbers)
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Total Transactions Analyzed",
        f"{summary['total_transactions']:,}",
        f"{summary['num_days']} days ({summary['timestamp_min']} → {summary['timestamp_max']})",
    )
with c2:
    render_kpi_card(
        "Genuine Transactions",
        f"{summary['genuine_transactions']:,}",
        f"{100.0 - summary['laundering_rate_pct']:.4f}% of all records",
    )
with c3:
    render_kpi_card(
        "Illicit / Laundering Cases",
        f"{summary['laundering_transactions']:,}",
        f"Base rate: {summary['laundering_rate_pct']:.4f}%",
    )
with c4:
    best_model = meta["best_chronological_model"]
    best_pr_auc = "N/A"
    best_roc_auc = "N/A"
    if exp_ab is not None:
        row = exp_ab[
            (exp_ab["experiment"] == "B_Chronological")
            & (exp_ab["split"] == "Test")
            & (exp_ab["model"] == best_model)
        ]
        if not row.empty:
            best_pr_auc = f"{row.iloc[0]['pr_auc']:.4f}"
            best_roc_auc = f"{row.iloc[0]['roc_auc']:.4f}"
    render_kpi_card(
        "Selected Best Model",
        best_model,
        f"Chrono Test PR-AUC: {best_pr_auc} | ROC-AUC: {best_roc_auc}",
    )

st.markdown("### Latest Chronological Test Evaluation Metrics")
if exp_ab is not None:
    chrono_test = exp_ab[
        (exp_ab["experiment"] == "B_Chronological") & (exp_ab["split"] == "Test")
    ]
    best_row = chrono_test[chrono_test["model"] == best_model]
    if not best_row.empty:
        r = best_row.iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi_card("PR-AUC", f"{r['pr_auc']:.4f}", "Primary imbalanced metric")
        with m2:
            render_kpi_card("ROC-AUC", f"{r['roc_auc']:.4f}", "Ranking discrimination")
        with m3:
            render_kpi_card("Precision", f"{r['precision']:.4f}", f"Threshold: {r['threshold']:.3f}")
        with m4:
            render_kpi_card("Recall", f"{r['recall']:.4f}", f"TP: {int(r['tp']):,} / FN: {int(r['fn']):,}")
        with m5:
            render_kpi_card("F1-Score", f"{r['f1']:.4f}", f"FPR: {r['fpr']:.5f}")

st.markdown("### Dataset Provenance & Model Version")
col_a, col_b = st.columns(2)
with col_a:
    st.info(
        f"**Dataset:** {summary['dataset_name']}\n\n"
        f"**Source Note:** {summary['dataset_source_note']}\n\n"
        f"**Target Column:** `Is Laundering` (`0` = Genuine, `1` = Illicit Laundering)"
    )
with col_b:
    st.info(
        f"**Training Timestamp (UTC):** `{meta['training_timestamp_utc']}`\n\n"
        f"**Chronological Split Boundaries:** Train `≤ {meta['train_end_day']}` ({meta['train_rows']:,} sampled rows) | "
        f"Val `≤ {meta['val_end_day']}` ({meta['val_rows']:,} rows) | "
        f"Test `> {meta['val_end_day']}` ({meta['test_rows']:,} rows)\n\n"
        f"**Leakage Controls:** Strict chronological sorting, prior-only account/bank velocity features, "
        f"preprocessing & threshold fitted strictly before test evaluation."
    )

st.markdown("### Dashboard Navigation Guide")
st.markdown(
    """
- **1. Data Overview:** Full-dataset statistics, preview table, class imbalance, missingness, and amount distributions.
- **2. Fraud Analysis:** Laundering rates across payment formats, currencies, hourly cycles, and network transfer structures.
- **3. Model Performance:** Baseline vs. enhanced features, 4-model comparison, confusion matrices, and global SHAP explainability.
- **4. Temporal Analysis:** Experiment A (Random) vs. Experiment B (Chronological), Experiment C (5 sequential test windows), and Experiment E (Retraining).
- **5. Drift Detection:** Experiment D PSI, KS, and Chi-squared covariate drift tests separated from label shift and performance change.
- **6. Prediction:** Interactive single-transaction risk scorer with local SHAP explanations and batch CSV scoring.
"""
)

render_disclaimer()
