"""Page 3: Model Performance, Confusion Matrices, SHAP Explainability & Reports."""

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

from components.data_access import (
    get_figure_path,
    load_csv_metric,
    load_json_metric,
    load_model_metadata,
)
from components.ui import inject_fintech_theme, render_section_banner, style_plotly_fig

st.set_page_config(page_title="Model Performance", page_icon="🤖", layout="wide")
inject_fintech_theme()

st.title("Model Performance & Explainable AI")
render_section_banner(
    "Imbalanced Classification Evaluation & SHAP Interpretability",
    "Because laundering represents ~0.12% of transactions, PR-AUC, Recall, Precision, and F1 are emphasized over raw Accuracy.",
)

exp_ab = load_csv_metric("exp_a_random_vs_exp_b_chronological.csv")
feat_comp = load_csv_metric("feature_set_comparison.csv")
shap_imp = load_csv_metric("shap_global_importance.csv")
shap_case = load_json_metric("shap_sample_case.json")
meta = load_model_metadata()

if exp_ab is None or meta is None:
    st.error("Model evaluation metrics not found. Run `python -m src.train` first.")
    st.stop()

chrono_test = exp_ab[
    (exp_ab["experiment"] == "B_Chronological") & (exp_ab["split"] == "Test")
].copy()

st.subheader("Chronological Held-Out Test Comparison (Jan 27 – Jan 31)")
display_cols = [
    "model",
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "fpr",
    "fnr",
    "tp",
    "fp",
    "fn",
    "tn",
    "threshold",
]
st.dataframe(
    chrono_test[display_cols].style.format(
        {
            "pr_auc": "{:.4f}",
            "roc_auc": "{:.4f}",
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1": "{:.4f}",
            "accuracy": "{:.5f}",
            "fpr": "{:.5f}",
            "fnr": "{:.4f}",
            "threshold": "{:.4f}",
        }
    ),
    use_container_width=True,
)

st.download_button(
    "Download Full Model Evaluation Report (CSV)",
    data=exp_ab.to_csv(index=False).encode("utf-8"),
    file_name="model_evaluation_report.csv",
    mime="text/csv",
)

melted = chrono_test.melt(
    id_vars="model",
    value_vars=["pr_auc", "roc_auc", "precision", "recall", "f1"],
    var_name="Metric",
    value_name="Score",
)
fig_cmp = px.bar(
    melted,
    x="model",
    y="Score",
    color="Metric",
    barmode="group",
    title="Chronological Test Metrics Across Trained Models",
)
st.plotly_chart(style_plotly_fig(fig_cmp, 410), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Confusion Matrix Explorer")
    selected_model = st.selectbox(
        "Select Model",
        options=chrono_test["model"].tolist(),
        index=chrono_test["model"].tolist().index(meta["best_chronological_model"])
        if meta["best_chronological_model"] in chrono_test["model"].tolist()
        else 0,
    )
    row = chrono_test[chrono_test["model"] == selected_model].iloc[0]
    z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
    fig_cm = px.imshow(
        z,
        x=["Pred Genuine (0)", "Pred Laundering (1)"],
        y=["Actual Genuine (0)", "Actual Laundering (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {selected_model}",
    )
    st.plotly_chart(style_plotly_fig(fig_cm, 360), use_container_width=True)

with col2:
    st.subheader("Baseline vs. Enhanced Feature Set")
    if feat_comp is not None:
        st.dataframe(
            feat_comp[["feature_set", "split", "pr_auc", "roc_auc", "precision", "recall", "f1"]],
            use_container_width=True,
        )
    st.markdown(
        """
        **Why Recall, Precision & PR-AUC Matter:**
        - **PR-AUC** focuses directly on minority-class precision-recall tradeoffs without being inflated by millions of true negatives.
        - **Recall** measures the fraction of actual laundering transactions caught.
        - **Precision** controls false-positive analyst alert fatigue.
        """
    )

st.markdown("---")
st.subheader("Explainable AI (SHAP) — Drivers of Fraud/Laundering Predictions")
st.info(
    "**Correlation vs. Causation:** SHAP values quantify each feature's statistical contribution to the model's "
    "predicted risk score relative to the dataset baseline; high SHAP importance reflects learned correlation, not proof of causal intent."
)

if shap_imp is not None:
    c_shap1, c_shap2 = st.columns(2)
    with c_shap1:
        fig_shap = px.bar(
            shap_imp.head(15).iloc[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Top 15 Global Features by Mean |SHAP Value|",
            labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature"},
            color_discrete_sequence=["#3B82F6"],
        )
        st.plotly_chart(style_plotly_fig(fig_shap, 430), use_container_width=True)
    with c_shap2:
        beeswarm = get_figure_path("16_shap_summary_beeswarm.png")
        if beeswarm is not None:
            st.image(str(beeswarm), caption="SHAP Beeswarm Summary Plot (Chronological Test Sample)")

if shap_case is not None:
    st.markdown(
        f"**Individual High-Risk Transaction Breakdown** "
        f"(Predicted Probability: `{shap_case['predicted_probability']:.4f}`, "
        f"Actual Label: `{shap_case['actual_label']}`)"
    )
    case_fig = get_figure_path("18_shap_individual_case.png")
    if case_fig is not None:
        st.image(str(case_fig), caption="Local Feature Contributions for Highest-Risk Held-Out Case")
