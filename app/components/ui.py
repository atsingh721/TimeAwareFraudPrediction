"""Shared fintech styling, KPI cards, and Plotly chart formatting helpers."""

from __future__ import annotations

import streamlit as st

FINTECH_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111C33 0%, #0F172A 100%);
        border: 1px solid #1E3A5F;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #60A5FA;
        margin-top: 0.25rem;
    }
    .section-banner {
        background: linear-gradient(90deg, rgba(30, 58, 138, 0.35), rgba(15, 23, 42, 0.2));
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1.1rem;
    }
    .disclaimer-box {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #FDE68A;
        font-size: 0.9rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.03em;
    }
</style>
"""


def inject_fintech_theme() -> None:
    st.markdown(FINTECH_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_banner(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-banner">
            <div style="font-size:1.1rem;font-weight:700;color:#F8FAFC;margin-bottom:0.2rem;">{title}</div>
            <div style="font-size:0.9rem;color:#CBD5E1;">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Academic Research Disclaimer:</strong> "
        "This application is an academic research prototype and must not be used as the sole basis for real financial decisions."
        "</div>",
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig, height: int = 400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#111C33",
        font=dict(color="#F1F5F9", size=12),
        height=height,
        margin=dict(l=30, r=20, t=48, b=35),
        legend=dict(bgcolor="rgba(17, 28, 51, 0.8)", bordercolor="#1E3A5F", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B")
    return fig
