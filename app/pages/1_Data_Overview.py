"""Page 1: Dataset Overview, Missingness, and Time/Amount Distributions."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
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
    load_preview_csv,
)
from components.ui import inject_fintech_theme, render_kpi_card, style_plotly_fig

st.set_page_config(page_title="Data Overview", page_icon="📊", layout="wide")
inject_fintech_theme()

st.title("Dataset Overview & Exploratory Analysis")
st.caption("Full-dataset statistics computed across all 45,406,931 transactions.")

summary = load_json_metric("full_dataset_summary.json")
daily_df = load_csv_metric("daily_summary.csv")
miss_df = load_csv_metric("missing_summary.csv")
quantiles = load_json_metric("amount_quantiles.json")
preview_df = load_preview_csv()

if summary is None or daily_df is None:
    st.error("Dataset metrics are missing. Run `python -m src.etl` first.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Rows", f"{summary['total_transactions']:,}", f"{summary['num_days']} daily partitions")
with c2:
    render_kpi_card("Laundering Rate", f"{summary['laundering_rate_pct']:.4f}%", f"{summary['laundering_transactions']:,} positives")
with c3:
    render_kpi_card("Cross-Currency Rate", f"{summary['cross_currency_pct']:.2f}%", f"Same bank: {summary['same_bank_pct']:.2f}%")
with c4:
    med_amt = f"{quantiles['p50']:.2f}" if quantiles else "N/A"
    p99_amt = f"{quantiles['p99']:.2f}" if quantiles else "N/A"
    render_kpi_card("Median Amount Paid", med_amt, f"99th pct: {p99_amt}")

st.subheader("Raw Dataset Preview (Sample Rows)")
if preview_df is not None:
    st.dataframe(preview_df.head(25), use_container_width=True, height=280)
else:
    st.info("Preview asset not found.")

col1, col2 = st.columns(2)
with col1:
    fig_vol = px.bar(
        daily_df,
        x="day",
        y="total_tx",
        title="Daily Transaction Volume (Jan 1 – Jan 31, 2019)",
        labels={"day": "Date", "total_tx": "Total Transactions"},
        color_discrete_sequence=["#3B82F6"],
    )
    st.plotly_chart(style_plotly_fig(fig_vol, 370), use_container_width=True)

with col2:
    fig_rate = px.line(
        daily_df,
        x="day",
        y="laundering_rate_pct",
        markers=True,
        title="Daily Laundering Rate (%) Over Time",
        labels={"day": "Date", "laundering_rate_pct": "Laundering Rate (%)"},
        color_discrete_sequence=["#EF4444"],
    )
    st.plotly_chart(style_plotly_fig(fig_rate, 370), use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    if miss_df is not None:
        fig_miss = px.bar(
            miss_df.sort_values("missing_count", ascending=True),
            x="missing_count",
            y="column",
            orientation="h",
            title="Missing Values ('(null)' Markers) Across All 45.4M Records",
            labels={"missing_count": "Missing Count", "column": "Column"},
            color_discrete_sequence=["#F59E0B"],
        )
        st.plotly_chart(style_plotly_fig(fig_miss, 370), use_container_width=True)

with col4:
    amt_fig_path = get_figure_path("07_amount_distribution.png")
    if amt_fig_path is not None:
        st.image(str(amt_fig_path), caption="Log1p(Amount Paid) Density: Genuine vs. Laundering")
    elif quantiles is not None:
        q_items = [(k, v) for k, v in quantiles.items() if k != "mean"]
        fig_q = go.Figure(
            go.Bar(x=[k for k, _ in q_items], y=[v for _, v in q_items], marker_color="#06B6D4")
        )
        fig_q.update_layout(title="Amount Paid Quantiles", yaxis_type="log")
        st.plotly_chart(style_plotly_fig(fig_q, 370), use_container_width=True)
