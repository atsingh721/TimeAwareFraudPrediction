"""Experiment E: Model Retraining Evaluation (Static vs. Expanding vs. Rolling Window).

Compares:
1. Original Historical Model (trained on Jan 1 - Jan 21, tuned on Jan 22 - Jan 26)
2. Expanding-Window Retrained Model (trained on Jan 1 - Jan 27, tuned on Jan 28)
3. Rolling-Window Retrained Model (trained on Jan 15 - Jan 27, tuned on Jan 28)

All models are evaluated strictly on future windows Jan 29 - Jan 31, using only
labels that would realistically have been available by the simulated cutoff (Jan 28).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import FIGURES_DIR, METRICS_DIR, ML_DATASET_PARQUET, MODELS_DIR, RANDOM_STATE
from src.evaluate import compute_classification_metrics, evaluate_temporal_windows, select_optimal_threshold
from src.features import engineer_transaction_features
from src.preprocessing import build_feature_preprocessor
from src.train import load_modeling_dataframe


def run_retraining_experiment(
    parquet_path: Path = ML_DATASET_PARQUET,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    t0 = time.time()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    meta_path = models_dir / "model_metadata.json"
    if meta_path.exists():
        xgb_params = json.loads(meta_path.read_text())["best_xgb_params"]
    else:
        xgb_params = {"max_depth": 6, "learning_rate": 0.08, "n_estimators": 180}

    df = load_modeling_dataframe(parquet_path)
    y_all = df["Is Laundering"].to_numpy(dtype=np.int8)
    X_all = engineer_transaction_features(df, include_causal_history=True)
    day_str = df["day"].astype(str)

    # Simulated retraining cutoff: end of Jan 28 (evaluating strictly on Jan 29-31)
    future_mask = (day_str >= "2019-01-29").to_numpy()
    X_future = X_all.loc[future_mask]
    y_future = y_all[future_mask]
    future_meta = df.loc[future_mask, ["day"]].reset_index(drop=True)

    strategies = [
        (
            "Original Historical (Jan 1-21)",
            (day_str <= "2019-01-21").to_numpy(),
            ((day_str > "2019-01-21") & (day_str <= "2019-01-26")).to_numpy(),
        ),
        (
            "Expanding Retrained (Jan 1-27)",
            (day_str <= "2019-01-27").to_numpy(),
            (day_str == "2019-01-28").to_numpy(),
        ),
        (
            "Rolling 13-Day Retrained (Jan 15-27)",
            ((day_str >= "2019-01-15") & (day_str <= "2019-01-27")).to_numpy(),
            (day_str == "2019-01-28").to_numpy(),
        ),
    ]

    overall_rows = []
    window_rows = []

    for strat_name, tr_mask, va_mask in strategies:
        X_tr, y_tr = X_all.loc[tr_mask], y_all[tr_mask]
        X_va, y_va = X_all.loc[va_mask], y_all[va_mask]
        pos_w = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))

        pipe = Pipeline(
            steps=[
                ("prep", build_feature_preprocessor("enhanced", scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        **xgb_params,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_w,
                        tree_method="hist",
                        eval_metric="aucpr",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr, y_tr)
        va_prob = pipe.predict_proba(X_va)[:, 1]
        opt_thr = select_optimal_threshold(y_va, va_prob)

        fut_prob = pipe.predict_proba(X_future)[:, 1]
        overall_m = compute_classification_metrics(y_future, fut_prob, threshold=opt_thr)
        overall_rows.append(
            {
                "strategy": strat_name,
                "train_rows": int(len(X_tr)),
                "train_positives": int(y_tr.sum()),
                **overall_m,
            }
        )

        wdf = evaluate_temporal_windows(
            df_meta=future_meta,
            y_true=y_future,
            y_prob=fut_prob,
            threshold=opt_thr,
            model_name=strat_name,
            window_col="day",
        )
        window_rows.append(wdf)
        print(
            f"[Exp E] {strat_name:36s} | Future Jan 29-31 PR-AUC={overall_m['pr_auc']:.4f} | "
            f"ROC-AUC={overall_m['roc_auc']:.4f} | F1={overall_m['f1']:.4f}"
        )

    overall_df = pd.DataFrame(overall_rows)
    windows_df = pd.concat(window_rows, ignore_index=True)

    overall_df.to_csv(metrics_dir / "exp_e_retraining_overall.csv", index=False)
    windows_df.to_csv(metrics_dir / "exp_e_retraining_windows.csv", index=False)

    # Plot figure 15
    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#F8FAFC",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": "#334155",
            "grid.alpha": 0.4,
            "legend.facecolor": "#1E293B",
            "legend.edgecolor": "#334155",
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.barplot(data=overall_df, x="strategy", y="pr_auc", ax=ax1, palette=["#EF4444", "#3B82F6", "#10B981"])
    ax1.set_title("Retraining Impact on Future PR-AUC (Jan 29–31)", fontweight="bold")
    ax1.set_ylabel("PR-AUC")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=12)
    ax1.grid(axis="y", linestyle="--")

    for strat in windows_df["model"].unique():
        sub = windows_df[windows_df["model"] == strat]
        ax2.plot(sub["window"], sub["pr_auc"], marker="o", linewidth=2, label=strat)
    ax2.set_title("Future Window PR-AUC by Retraining Strategy", fontweight="bold")
    ax2.set_ylabel("PR-AUC")
    ax2.grid(True, linestyle="--")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "15_retraining_comparison.png", dpi=150)
    plt.close(fig)

    print(f"[Exp E] Completed in {time.time() - t0:.1f}s.")
    return overall_df


if __name__ == "__main__":
    run_retraining_experiment()
