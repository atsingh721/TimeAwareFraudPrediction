"""Page 4: Temporal Performance, Random vs. Chronological, and Retraining Experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from components.data_access import load_csv_metric, load_model_metadata
from components.ui import inject_fintech_theme, render_section_banner, style_plotly_fig

st.set_page_config(page_title="Temporal Analysis", page_icon="⏳", layout="wide")
inject_fintech_theme()

st.title("Time-Aware Generalization & Retraining Analysis")
render_section_banner(
    "Experiments A, B, C & E",
    "Measuring how random train/test splitting compares against strict chronological deployment, sequential daily test windows, and periodic retraining.",
)

exp_ab = load_csv_metric("exp_a_random_vs_exp_b_chronological.csv")
exp_c = load_csv_metric("exp_c_temporal_windows.csv")
exp_e_all = load_csv_metric("exp_e_retraining_overall.csv")
exp_e_win = load_csv_metric("exp_e_retraining_windows.csv")
meta = load_model_metadata()

if exp_ab is None or exp_c is None:
    st.error("Temporal experiment metrics not found. Run `python -m src.train` first.")
    st.stop()

st.subheader("Experiment A (Random Split) vs. Experiment B (Chronological Split)")
st.markdown(
    "Random splitting mixes transactions from all 31 days into both training and test sets, leaking future behavior "
    "and seasonal patterns. Chronological splitting trains strictly on **Jan 1–21**, tunes thresholds on **Jan 22–26**, "
    "and tests on **Jan 27–31**."
)

test_ab = exp_ab[exp_ab["split"] == "Test"].copy()
test_ab["Split Strategy"] = test_ab["experiment"].map(
    {"A_Random": "Random Split (Exp A)", "B_Chronological": "Chronological Split (Exp B)"}
)

col1, col2 = st.columns(2)
with col1:
    fig_pr = px.bar(
        test_ab,
        x="model",
        y="pr_auc",
        color="Split Strategy",
        barmode="group",
        title="Test PR-AUC: Random vs. Chronological",
        color_discrete_map={
            "Random Split (Exp A)": "#06B6D4",
            "Chronological Split (Exp B)": "#EF4444",
        },
    )
    st.plotly_chart(style_plotly_fig(fig_pr, 380), use_container_width=True)

with col2:
    fig_roc = px.bar(
        test_ab,
        x="model",
        y="roc_auc",
        color="Split Strategy",
        barmode="group",
        title="Test ROC-AUC: Random vs. Chronological",
        color_discrete_map={
            "Random Split (Exp A)": "#06B6D4",
            "Chronological Split (Exp B)": "#EF4444",
        },
    )
    st.plotly_chart(style_plotly_fig(fig_roc, 380), use_container_width=True)

st.markdown("---")
st.subheader("Experiment C: Sequential Temporal Windows (Jan 27 – Jan 31)")
metric_choice = st.selectbox(
    "Select Metric to Track Across Test Windows",
    options=["pr_auc", "roc_auc", "recall", "precision", "f1", "positive_rate_pct"],
    index=0,
)
fig_win = px.line(
    exp_c,
    x="window",
    y=metric_choice,
    color="model",
    markers=True,
    title=f"Sequential Window Trajectory: {metric_choice}",
    labels={"window": "Held-Out Test Day", metric_choice: metric_choice},
)
st.plotly_chart(style_plotly_fig(fig_win, 400), use_container_width=True)
st.dataframe(
    exp_c[["window", "model", "total_count", "positive_count", "positive_rate_pct", "pr_auc", "roc_auc", "precision", "recall", "f1"]],
    use_container_width=True,
)

st.markdown("---")
st.subheader("Experiment E: Model Retraining Evaluation (Jan 29 – Jan 31 Future Period)")
if exp_e_all is not None and exp_e_win is not None:
    st.markdown(
        "Simulates a realistic retraining checkpoint at the end of **Jan 28**, comparing the original historical model "
        "(Jan 1–21) against Expanding-Window (Jan 1–27) and Rolling 13-Day (Jan 15–27) retrained models on strictly future days **Jan 29–31**."
    )
    c_e1, c_e2 = st.columns(2)
    with c_e1:
        fig_e_bar = px.bar(
            exp_e_all,
            x="strategy",
            y="pr_auc",
            color="strategy",
            title="Overall Future PR-AUC (Jan 29–31) by Retraining Strategy",
        )
        st.plotly_chart(style_plotly_fig(fig_e_bar, 370), use_container_width=True)
    with c_e2:
        fig_e_line = px.line(
            exp_e_win,
            x="window",
            y="pr_auc",
            color="model",
            markers=True,
            title="Day-by-Day Future PR-AUC Comparison",
        )
        st.plotly_chart(style_plotly_fig(fig_e_line, 370), use_container_width=True)

    st.dataframe(
        exp_e_all[["strategy", "train_rows", "train_positives", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr"]],
        use_container_width=True,
    )
else:
    st.info("Retraining metrics not generated yet. Run `python -m src.retrain`.")
