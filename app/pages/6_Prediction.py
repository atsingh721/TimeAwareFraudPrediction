"""Page 6: Interactive Single-Transaction & Batch CSV Risk Prediction."""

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

from components.data_access import load_batch_template_bytes, load_model_metadata
from components.ui import (
    inject_fintech_theme,
    render_disclaimer,
    render_kpi_card,
    render_section_banner,
    style_plotly_fig,
)
from src.config import CURRENCIES, MODELS_DIR, PAYMENT_FORMATS
from src.predict import (
    ModelArtifactMissingError,
    predict_batch_dataframe,
    predict_single_transaction,
)

st.set_page_config(page_title="Fraud Prediction", page_icon="⚡", layout="wide")
inject_fintech_theme()

st.title("Interactive Transaction Risk Prediction")
render_disclaimer()

meta = load_model_metadata()
if meta is None:
    st.error("Model metadata missing. Run `python -m src.train` to generate artifacts.")
    st.stop()

render_section_banner(
    "Explicit Interactive Prediction Schema",
    "Manual and batch predictions use a dedicated XGBoost pipeline trained strictly on the 9 transaction-level fields below "
    "(no silent dummy mapping for unseen historical account counters).",
)

with st.expander("View Interactive Model Metadata & Chronological Performance"):
    im = meta["interactive_test_metrics"]
    st.write(
        f"**Model:** XGBoost (Interactive Transaction Schema) | **Training UTC:** `{meta['training_timestamp_utc']}` | "
        f"**Decision Threshold (Val-tuned):** `{meta['interactive_threshold']:.4f}`"
    )
    st.write(
        f"**Chronological Test (Jan 27–31):** PR-AUC = `{im['pr_auc']:.4f}`, ROC-AUC = `{im['roc_auc']:.4f}`, "
        f"Precision = `{im['precision']:.4f}`, Recall = `{im['recall']:.4f}`, F1 = `{im['f1']:.4f}`"
    )

tab_single, tab_batch = st.tabs(["Single Transaction Scorer", "Batch CSV Prediction"])

with tab_single:
    with st.form("single_tx_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amt_paid = st.number_input("Amount Paid", min_value=0.0, value=1250.0, step=10.0)
            amt_rec = st.number_input("Amount Received", min_value=0.0, value=1250.0, step=10.0)
            pay_fmt = st.selectbox("Payment Format", options=PAYMENT_FORMATS, index=0)
        with c2:
            pay_curr = st.selectbox(
                "Payment Currency",
                options=CURRENCIES,
                index=CURRENCIES.index("US Dollar"),
            )
            rec_curr = st.selectbox(
                "Receiving Currency",
                options=CURRENCIES,
                index=CURRENCIES.index("US Dollar"),
            )
            hour = st.slider("Hour of Day (0–23)", min_value=0, max_value=23, value=14)
        with c3:
            dow_map = {
                "Monday (0)": 0,
                "Tuesday (1)": 1,
                "Wednesday (2)": 2,
                "Thursday (3)": 3,
                "Friday (4)": 4,
                "Saturday (5)": 5,
                "Sunday (6)": 6,
            }
            dow_label = st.selectbox("Day of Week", options=list(dow_map.keys()), index=2)
            same_bank = st.checkbox("Same Bank Transfer (From Bank == To Bank)", value=False)
            self_acct = st.checkbox("Self-Account Transfer (From Account == To Account)", value=False)

        submitted = st.form_submit_button("Predict Fraud / Laundering Risk", type="primary")

    if submitted:
        tx_payload = {
            "Amount Paid": float(amt_paid),
            "Amount Received": float(amt_rec),
            "Payment Currency": pay_curr,
            "Receiving Currency": rec_curr,
            "Payment Format": pay_fmt,
            "hour": int(hour),
            "day_of_week": int(dow_map[dow_label]),
            "is_same_bank": int(same_bank),
            "is_self_account": int(self_acct),
        }
        try:
            res = predict_single_transaction(tx_payload, MODELS_DIR)
        except ModelArtifactMissingError as exc:
            st.error(str(exc))
            st.stop()

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card(
                "Predicted Risk Probability",
                f"{res.probability * 100:.2f}%",
                f"Decision threshold: {res.threshold_used:.4f}",
            )
        with k2:
            cls_label = "Illicit / Laundering (1)" if res.predicted_class == 1 else "Genuine (0)"
            render_kpi_card("Predicted Class", cls_label, "Based on validation-tuned cutoff")
        with k3:
            render_kpi_card("Risk Indicator", res.risk_tier, "Model-estimated risk tier")

        st.subheader("Local Prediction Explanation (SHAP Contributions)")
        contrib_df = pd.DataFrame(res.contributions).iloc[::-1]
        fig_loc = px.bar(
            contrib_df,
            x="shap_contribution",
            y="feature",
            color="direction",
            orientation="h",
            title="Top Feature Contributions to This Transaction's Score",
            color_discrete_map={
                "Increases Risk": "#EF4444",
                "Decreases Risk": "#10B981",
            },
        )
        st.plotly_chart(style_plotly_fig(fig_loc, 360), use_container_width=True)
        st.caption(
            "Positive SHAP bars push the model's risk estimate higher; negative bars push it lower. "
            "Feature contributions reflect learned statistical associations, not causal proof."
        )

with tab_batch:
    st.markdown(
        "Upload a CSV matching either the raw IBM AML column layout (`Timestamp`, `From Bank`, `From Account`, "
        "`To Bank`, `To Account`, `Amount Received`, `Receiving Currency`, `Amount Paid`, `Payment Currency`, `Payment Format`) "
        "or the interactive 9-column schema."
    )
    tpl_bytes = load_batch_template_bytes()
    if tpl_bytes is not None:
        st.download_button(
            "Download Sample CSV Template",
            data=tpl_bytes,
            file_name="sample_batch_template.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload Transactions CSV (max 25 MB, up to 50,000 rows)", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            if len(raw_df) > 50_000:
                st.error("Uploaded CSV exceeds the 50,000-row safety limit for interactive scoring.")
            elif raw_df.empty:
                st.warning("Uploaded CSV is empty.")
            else:
                scored_df = predict_batch_dataframe(raw_df, MODELS_DIR)
                st.success(f"Scored {len(scored_df):,} transactions.")
                flagged = int((scored_df["predicted_is_laundering"] == 1).sum())
                st.write(
                    f"**Flagged Elevated/High Risk:** `{flagged:,}` / `{len(scored_df):,}` "
                    f"({flagged / len(scored_df) * 100:.2f}%)"
                )
                st.dataframe(scored_df.head(50), use_container_width=True)
                st.download_button(
                    "Download Scored Predictions (CSV)",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_batch_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
