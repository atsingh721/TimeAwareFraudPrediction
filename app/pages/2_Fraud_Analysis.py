"""Page 2: Transaction Pattern & Laundering Risk Analysis."""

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

from components.data_access import get_figure_path, load_csv_metric
from components.ui import inject_fintech_theme, render_section_banner, style_plotly_fig

st.set_page_config(page_title="Fraud Pattern Analysis", page_icon="🔍", layout="wide")
inject_fintech_theme()

st.title("Transaction & Laundering Pattern Analysis")
render_section_banner(
    "Behavioral & Structural Risk Signals",
    "Examining how illicit laundering prevalence varies by payment channel, currency, time-of-day, and transfer topology.",
)

fmt_df = load_csv_metric("format_summary.csv")
curr_df = load_csv_metric("currency_summary.csv")
hr_df = load_csv_metric("hourly_summary.csv")
daily_df = load_csv_metric("daily_summary.csv")

if fmt_df is None or curr_df is None or hr_df is None:
    st.error("Aggregated EDA metrics not found. Run `python -m src.etl` first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    fig_fmt_rate = px.bar(
        fmt_df.sort_values("laundering_rate_pct", ascending=True),
        x="laundering_rate_pct",
        y="payment_format",
        orientation="h",
        title="Laundering Rate (%) by Payment Format",
        labels={"laundering_rate_pct": "Laundering Rate (%)", "payment_format": "Payment Format"},
        color="laundering_rate_pct",
        color_continuous_scale="Reds",
    )
    st.plotly_chart(style_plotly_fig(fig_fmt_rate, 380), use_container_width=True)

with col2:
    fig_fmt_vol = px.bar(
        fmt_df.sort_values("total_tx", ascending=True),
        x="total_tx",
        y="payment_format",
        orientation="h",
        title="Transaction Volume by Payment Format",
        labels={"total_tx": "Total Transactions", "payment_format": "Payment Format"},
        color_discrete_sequence=["#06B6D4"],
    )
    st.plotly_chart(style_plotly_fig(fig_fmt_vol, 380), use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig_curr = px.bar(
        curr_df.sort_values("laundering_rate_pct", ascending=True),
        x="laundering_rate_pct",
        y="payment_currency",
        orientation="h",
        title="Laundering Rate (%) by Payment Currency",
        labels={"laundering_rate_pct": "Laundering Rate (%)", "payment_currency": "Currency"},
        color="laundering_rate_pct",
        color_continuous_scale="YlOrRd",
    )
    st.plotly_chart(style_plotly_fig(fig_curr, 430), use_container_width=True)

with col4:
    fig_hr = px.line(
        hr_df,
        x="hour",
        y="laundering_rate_pct",
        markers=True,
        title="Hourly Laundering Rate (%) Across 24-Hour Cycle",
        labels={"hour": "Hour of Day", "laundering_rate_pct": "Laundering Rate (%)"},
        color_discrete_sequence=["#EF4444"],
    )
    st.plotly_chart(style_plotly_fig(fig_hr, 430), use_container_width=True)

if daily_df is not None:
    st.subheader("Structural Transfer Composition Over Time")
    fig_struct = px.line(
        daily_df,
        x="day",
        y=["cross_currency_pct", "same_bank_pct", "self_account_pct"],
        title="Daily Percentage of Cross-Currency, Same-Bank, and Self-Account Transfers",
        labels={"day": "Date", "value": "Percentage (%)", "variable": "Pattern"},
    )
    st.plotly_chart(style_plotly_fig(fig_struct, 360), use_container_width=True)

struct_fig = get_figure_path("08_structural_patterns.png")
if struct_fig is not None:
    st.image(str(struct_fig), caption="Laundering Rate (%) by Structural Transfer Patterns (10% Chronological Sample)")
