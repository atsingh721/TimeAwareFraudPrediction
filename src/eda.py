"""Exploratory Data Analysis (EDA) visualization generator using real computed metrics."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, METRICS_DIR, ML_DATASET_PARQUET

# Consistent fintech styling
NAVY_BG = "#0F172A"
CARD_BG = "#1E293B"
BLUE_ACCENT = "#3B82F6"
CYAN_ACCENT = "#06B6D4"
RED_ACCENT = "#EF4444"
AMBER_ACCENT = "#F59E0B"
TEXT_COLOR = "#F8FAFC"
GRID_COLOR = "#334155"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": NAVY_BG,
            "axes.facecolor": CARD_BG,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.4,
            "legend.facecolor": CARD_BG,
            "legend.edgecolor": GRID_COLOR,
            "font.size": 10,
        }
    )


def generate_eda_figures(
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
    sample_parquet: Path = ML_DATASET_PARQUET,
) -> list[Path]:
    """Generate all EDA figures from real full-dataset aggregates and chronological sample."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()
    saved: list[Path] = []

    summary = json.loads((metrics_dir / "full_dataset_summary.json").read_text())
    daily_df = pd.read_csv(metrics_dir / "daily_summary.csv")
    fmt_df = pd.read_csv(metrics_dir / "format_summary.csv").sort_values(
        "laundering_rate_pct", ascending=True
    )
    curr_df = pd.read_csv(metrics_dir / "currency_summary.csv").sort_values(
        "laundering_rate_pct", ascending=True
    )
    hr_df = pd.read_csv(metrics_dir / "hourly_summary.csv")
    miss_df = pd.read_csv(metrics_dir / "missing_summary.csv")

    # 1. Class distribution (Genuine vs Laundering)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = ["Genuine (0)", "Illicit / Laundering (1)"]
    counts = [summary["genuine_transactions"], summary["laundering_transactions"]]
    bars = ax.bar(labels, counts, color=[BLUE_ACCENT, RED_ACCENT], width=0.5)
    ax.set_yscale("log")
    ax.set_title("Class Distribution Across 45.4M Transactions (Log Scale)", pad=12, fontweight="bold")
    ax.set_ylabel("Transaction Count (log scale)")
    ax.grid(axis="y", linestyle="--")
    for bar, cnt in zip(bars, counts):
        pct = cnt / summary["total_transactions"] * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt * 1.15,
            f"{cnt:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.tight_layout()
    p1 = figures_dir / "01_class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Daily Volume and Laundering Rate Over Time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    x_idx = np.arange(len(daily_df))
    ax1.bar(x_idx, daily_df["total_tx"] / 1e6, color=BLUE_ACCENT, alpha=0.85, label="Daily Volume (M)")
    ax1.set_ylabel("Transactions (Millions)")
    ax1.set_title("Daily Transaction Volume & Laundering Rate (Jan 1 – Jan 31, 2019)", pad=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper left")

    ax2.plot(
        x_idx,
        daily_df["laundering_rate_pct"],
        color=RED_ACCENT,
        marker="o",
        linewidth=2,
        markersize=4,
        label="Laundering Rate (%)",
    )
    ax2.set_ylabel("Laundering Rate (%)")
    ax2.set_xlabel("Date (2019)")
    ax2.set_xticks(x_idx[::2])
    ax2.set_xticklabels(daily_df["day"].iloc[::2], rotation=45, ha="right")
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    p2 = figures_dir / "02_daily_volume_and_rate.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Missing-Value Analysis
    fig, ax = plt.subplots(figsize=(9, 4.8))
    miss_sorted = miss_df.sort_values("missing_count", ascending=True)
    ax.barh(miss_sorted["column"], miss_sorted["missing_count"], color=AMBER_ACCENT)
    ax.set_title("Missing Values Count per Column (All 45,406,931 Rows)", pad=12, fontweight="bold")
    ax.set_xlabel("Missing Records Count ('(null)' markers)")
    ax.grid(axis="x", linestyle="--")
    for idx, (cnt, pct) in enumerate(zip(miss_sorted["missing_count"], miss_sorted["missing_pct"])):
        if cnt > 0:
            ax.text(cnt + 40, idx, f"{cnt:,} ({pct:.4f}%)", va="center", fontsize=9)
    fig.tight_layout()
    p3 = figures_dir / "03_missing_values.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Payment Format Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.barh(fmt_df["payment_format"], fmt_df["total_tx"] / 1e6, color=CYAN_ACCENT)
    ax1.set_title("Transaction Volume by Payment Format", fontweight="bold")
    ax1.set_xlabel("Volume (Millions)")
    ax1.grid(axis="x", linestyle="--")

    ax2.barh(fmt_df["payment_format"], fmt_df["laundering_rate_pct"], color=RED_ACCENT)
    ax2.set_title("Laundering Rate (%) by Payment Format", fontweight="bold")
    ax2.set_xlabel("Laundering Rate (%)")
    ax2.grid(axis="x", linestyle="--")
    for idx, rate in enumerate(fmt_df["laundering_rate_pct"]):
        ax2.text(rate + 0.005, idx, f"{rate:.4f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    p4 = figures_dir / "04_payment_format_analysis.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Currency Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    ax1.barh(curr_df["payment_currency"], curr_df["total_tx"] / 1e6, color=BLUE_ACCENT)
    ax1.set_title("Transaction Volume by Payment Currency", fontweight="bold")
    ax1.set_xlabel("Volume (Millions)")
    ax1.grid(axis="x", linestyle="--")

    ax2.barh(curr_df["payment_currency"], curr_df["laundering_rate_pct"], color=AMBER_ACCENT)
    ax2.set_title("Laundering Rate (%) by Payment Currency", fontweight="bold")
    ax2.set_xlabel("Laundering Rate (%)")
    ax2.grid(axis="x", linestyle="--")
    fig.tight_layout()
    p5 = figures_dir / "05_currency_analysis.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Hourly Pattern
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    ax2 = ax1.twinx()
    ax1.bar(hr_df["hour"], hr_df["total_tx"] / 1e6, color=BLUE_ACCENT, alpha=0.45, label="Volume (M)")
    ax2.plot(
        hr_df["hour"],
        hr_df["laundering_rate_pct"],
        color=RED_ACCENT,
        marker="o",
        linewidth=2,
        label="Laundering Rate (%)",
    )
    ax1.set_title("Hourly Transaction Volume vs. Laundering Rate", pad=12, fontweight="bold")
    ax1.set_xlabel("Hour of Day (00–23)")
    ax1.set_ylabel("Volume (Millions)")
    ax2.set_ylabel("Laundering Rate (%)", color=RED_ACCENT)
    ax1.set_xticks(range(24))
    ax1.grid(axis="y", linestyle="--")
    fig.tight_layout()
    p6 = figures_dir / "06_hourly_patterns.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Amount Paid Distribution (from 10% chronological sample)
    if sample_parquet.exists():
        sample_df = pd.read_parquet(
            sample_parquet,
            columns=[
                "Amount Paid",
                "Is Laundering",
                "is_cross_currency",
                "is_same_bank",
                "is_self_account",
            ],
        )
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        gen_log = np.log1p(
            np.maximum(sample_df.loc[sample_df["Is Laundering"] == 0, "Amount Paid"].dropna(), 0)
        )
        pos_log = np.log1p(
            np.maximum(sample_df.loc[sample_df["Is Laundering"] == 1, "Amount Paid"].dropna(), 0)
        )
        sns.kdeplot(gen_log, ax=ax, color=BLUE_ACCENT, fill=True, alpha=0.35, label="Genuine (0)")
        sns.kdeplot(pos_log, ax=ax, color=RED_ACCENT, fill=True, alpha=0.35, label="Laundering (1)")
        ax.set_title("Log1p(Amount Paid) Density: Genuine vs. Laundering", pad=12, fontweight="bold")
        ax.set_xlabel("log1p(Amount Paid)")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, linestyle="--")
        fig.tight_layout()
        p7 = figures_dir / "07_amount_distribution.png"
        fig.savefig(p7, dpi=150)
        plt.close(fig)
        saved.append(p7)

        # 8. Structural Pattern Flags vs Laundering Rate
        flag_rows = []
        for col, label in [
            ("is_cross_currency", "Cross-Currency"),
            ("is_same_bank", "Same Bank"),
            ("is_self_account", "Self-Account"),
        ]:
            for val, state in [(0, "No"), (1, "Yes")]:
                sub = sample_df[sample_df[col] == val]
                rate = sub["Is Laundering"].mean() * 100.0 if len(sub) else 0.0
                flag_rows.append({"Pattern": label, "Flag": state, "Rate": rate})
        flag_df = pd.DataFrame(flag_rows)
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        sns.barplot(data=flag_df, x="Pattern", y="Rate", hue="Flag", ax=ax, palette=[BLUE_ACCENT, RED_ACCENT])
        ax.set_title("Laundering Rate (%) by Structural Transfer Patterns", pad=12, fontweight="bold")
        ax.set_ylabel("Laundering Rate (%)")
        ax.grid(axis="y", linestyle="--")
        fig.tight_layout()
        p8 = figures_dir / "08_structural_patterns.png"
        fig.savefig(p8, dpi=150)
        plt.close(fig)
        saved.append(p8)

    return saved


if __name__ == "__main__":
    paths = generate_eda_figures()
    print(f"Generated {len(paths)} EDA figures:")
    for p in paths:
        print(f"  - {p}")
