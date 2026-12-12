"""Page 5: Statistical Concept & Covariate Drift Detection (Experiment D)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from components.data_access import load_csv_metric, load_model_metadata
from components.ui import inject_fintech_theme, render_section_banner, style_plotly_fig

st.set_page_config(page_title="Drift Detection", page_icon="📡", layout="wide")
inject_fintech_theme()

st.title("Statistical Drift Detection & Distribution Shifts")
render_section_banner(
    "Experiment D: Separating Feature Drift, Label Shift & Performance Decay",
    "Uses Population Stability Index (PSI), Kolmogorov-Smirnov (KS) tests, and Chi-squared tests against the Jan 1–21 training baseline. "
    "A feature is labeled 'Significant Drift' only when PSI ≥ 0.25 (or 'Moderate Shift' for 0.10 ≤ PSI < 0.25).",
)

feat_drift = load_csv_metric("exp_d_feature_drift.csv")
win_drift = load_csv_metric("exp_d_window_drift_summary.csv")
exp_c = load_csv_metric("exp_c_temporal_windows.csv")
meta = load_model_metadata()

if feat_drift is None or win_drift is None:
    st.error("Drift metrics not found. Run `python -m src.train` first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    fig_psi_trend = px.line(
        win_drift,
        x="window",
        y=["mean_psi", "max_psi"],
        markers=True,
        title="Covariate Drift Trends Over Time (Mean & Max PSI vs. Training Baseline)",
        labels={"window": "Evaluation Day", "value": "PSI", "variable": "Metric"},
    )
    fig_psi_trend.add_hline(y=0.10, line_dash="dot", line_color="#F59E0B", annotation_text="Moderate (0.10)")
    fig_psi_trend.add_hline(y=0.25, line_dash="dash", line_color="#EF4444", annotation_text="Significant (0.25)")
    st.plotly_chart(style_plotly_fig(fig_psi_trend, 380), use_container_width=True)

with col2:
    fig_lbl = px.line(
        win_drift,
        x="window",
        y="window_positive_rate_pct",
        markers=True,
        title="Label Distribution Shift: Laundering Rate (%) Over Time",
        labels={"window": "Evaluation Day", "window_positive_rate_pct": "Laundering Rate (%)"},
        color_discrete_sequence=["#EF4444"],
    )
    ref_rate = float(win_drift["ref_positive_rate_pct"].iloc[0])
    fig_lbl.add_hline(y=ref_rate, line_dash="dash", line_color="#3B82F6", annotation_text=f"Train Baseline ({ref_rate:.4f}%)")
    st.plotly_chart(style_plotly_fig(fig_lbl, 380), use_container_width=True)

st.subheader("Covariate Drift vs. Model Performance Overlay")
if exp_c is not None and meta is not None:
    best_model = meta["best_chronological_model"]
    best_win = exp_c[exp_c["model"] == best_model]
    merged = pd.merge(best_win, win_drift, on="window", how="inner")
    st.dataframe(
        merged[
            [
                "window",
                "window_tx_count",
                "window_positive_rate_pct",
                "mean_psi",
                "max_psi",
                "num_significant_psi_features",
                "pr_auc",
                "roc_auc",
                "recall",
                "precision",
            ]
        ],
        use_container_width=True,
    )
    st.caption(
        "Note: Feature drift (covariate shift) and label base-rate shift do not automatically imply concept drift "
        "(change in P(Y|X)); comparing PSI alongside PR-AUC and Recall separates pure volume/prior shifts from genuine degradation."
    )

st.subheader("Per-Feature Statistical Drift Explorer (PSI, KS & Chi-Squared)")
selected_window = st.selectbox(
    "Filter by Evaluation Window",
    options=sorted(feat_drift["window"].unique().tolist()),
    index=len(feat_drift["window"].unique()) - 1,
)
win_table = feat_drift[feat_drift["window"] == selected_window].sort_values("psi", ascending=False)
st.dataframe(
    win_table[
        ["feature", "feature_type", "psi", "psi_status", "ks_stat", "tvd", "p_value", "significant_stat_test"]
    ],
    use_container_width=True,
)

piv = feat_drift.pivot(index="feature", columns="window", values="psi")
fig_heat = px.imshow(
    piv,
    color_continuous_scale="YlOrRd",
    aspect="auto",
    title="Feature PSI Matrix Across Validation & Held-Out Test Days",
)
st.plotly_chart(style_plotly_fig(fig_heat, 540), use_container_width=True)
