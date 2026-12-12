"""Training pipeline and Experiments A, B, C, D for Time-Aware Fraud Prediction."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    DATASET_NAME,
    FIGURES_DIR,
    METRICS_DIR,
    ML_DATASET_PARQUET,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.drift import compute_window_drift_report
from src.evaluate import (
    compute_classification_metrics,
    evaluate_temporal_windows,
    select_optimal_threshold,
)
from src.features import (
    BASELINE_CAT_FEATURES,
    BASELINE_NUM_FEATURES,
    ENHANCED_CAT_FEATURES,
    ENHANCED_NUM_FEATURES,
    INTERACTIVE_RAW_COLUMNS,
    engineer_transaction_features,
)
from src.preprocessing import build_feature_preprocessor, build_interactive_preprocessor

TRAIN_END_DAY = "2019-01-21"
VAL_END_DAY = "2019-01-26"

NAVY_BG = "#0F172A"
CARD_BG = "#1E293B"
BLUE_ACCENT = "#3B82F6"
CYAN_ACCENT = "#06B6D4"
RED_ACCENT = "#EF4444"
AMBER_ACCENT = "#F59E0B"
GREEN_ACCENT = "#10B981"
TEXT_COLOR = "#F8FAFC"
GRID_COLOR = "#334155"


def _apply_plot_style() -> None:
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


def load_modeling_dataframe(parquet_path: Path = ML_DATASET_PARQUET) -> pd.DataFrame:
    """Load chronological sample Parquet and verify monotonic epoch ordering."""
    df = pd.read_parquet(parquet_path)
    if not df["epoch_sec"].is_monotonic_increasing:
        df = df.sort_values("epoch_sec", kind="mergesort").reset_index(drop=True)
    return df


def split_chronological(df: pd.DataFrame) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Return strict chronological Train / Val / Test indices using explicit day boundaries."""
    day_str = df["day"].astype(str)
    train_idx = df.index[day_str <= TRAIN_END_DAY]
    val_idx = df.index[(day_str > TRAIN_END_DAY) & (day_str <= VAL_END_DAY)]
    test_idx = df.index[day_str > VAL_END_DAY]
    return train_idx, val_idx, test_idx


def _tune_xgb_with_timeseries_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_set: str,
) -> dict:
    """Tune XGBoost hyperparameters strictly using TimeSeriesSplit CV on training data."""
    # Use chronological 3-fold TimeSeriesSplit on last 800k train rows for fast tuning
    n = len(X_train)
    sub_start = max(0, n - 800_000)
    X_cv = X_train.iloc[sub_start:].reset_index(drop=True)
    y_cv = y_train[sub_start:]

    tscv = TimeSeriesSplit(n_splits=3)
    candidates = [
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 150},
        {"max_depth": 6, "learning_rate": 0.08, "n_estimators": 180},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 220},
    ]

    best_score = -1.0
    best_params = candidates[1]
    cv_records = []

    for params in candidates:
        fold_scores = []
        for tr_i, va_i in tscv.split(X_cv):
            y_tr_f = y_cv[tr_i]
            y_va_f = y_cv[va_i]
            if y_tr_f.sum() == 0 or y_va_f.sum() == 0:
                continue
            pos_w = float((len(y_tr_f) - y_tr_f.sum()) / max(y_tr_f.sum(), 1))
            pipe = Pipeline(
                steps=[
                    ("prep", build_feature_preprocessor(feature_set=feature_set, scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            **params,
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
            pipe.fit(X_cv.iloc[tr_i], y_tr_f)
            probs = pipe.predict_proba(X_cv.iloc[va_i])[:, 1]
            m = compute_classification_metrics(y_va_f, probs, threshold=0.5)
            fold_scores.append(m["pr_auc"])
        mean_pr_auc = float(np.mean(fold_scores)) if fold_scores else 0.0
        cv_records.append({**params, "mean_cv_pr_auc": mean_pr_auc})
        if mean_pr_auc > best_score:
            best_score = mean_pr_auc
            best_params = params

    return {"best_params": best_params, "best_cv_pr_auc": best_score, "cv_trials": cv_records}


def _build_models(scale_pos_weight: float, xgb_params: dict) -> dict[str, tuple[Pipeline, bool]]:
    """Return dict of model_name -> (Pipeline, needs_scaling) with balanced handling."""
    return {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("prep", build_feature_preprocessor("enhanced", scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            max_iter=500,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            True,
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("prep", build_feature_preprocessor("enhanced", scale_numeric=False)),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            max_depth=10,
                            min_samples_leaf=50,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            False,
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("prep", build_feature_preprocessor("enhanced", scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=80,
                            max_depth=14,
                            min_samples_leaf=20,
                            max_samples=0.35,
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            False,
        ),
        "XGBoost": (
            Pipeline(
                steps=[
                    ("prep", build_feature_preprocessor("enhanced", scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            **xgb_params,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            scale_pos_weight=scale_pos_weight,
                            tree_method="hist",
                            eval_metric="aucpr",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            False,
        ),
    }


def run_all_training_and_experiments(
    parquet_path: Path = ML_DATASET_PARQUET,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Execute feature-set comparison, Experiments A/B/C/D, and save compact models."""
    t0 = time.time()
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_plot_style()

    print("[Train] Loading chronological dataset...")
    df = load_modeling_dataframe(parquet_path)
    y_all = df["Is Laundering"].to_numpy(dtype=np.int8)

    print("[Train] Engineering Baseline and Enhanced features...")
    X_enhanced = engineer_transaction_features(df, include_causal_history=True)
    X_baseline = X_enhanced[BASELINE_NUM_FEATURES + BASELINE_CAT_FEATURES]

    train_idx, val_idx, test_idx = split_chronological(df)
    X_tr, y_tr = X_enhanced.loc[train_idx], y_all[train_idx]
    X_va, y_va = X_enhanced.loc[val_idx], y_all[val_idx]
    X_te, y_te = X_enhanced.loc[test_idx], y_all[test_idx]

    print(
        f"[Split Chronological] Train={len(train_idx):,} ({y_tr.sum():,} pos), "
        f"Val={len(val_idx):,} ({y_va.sum():,} pos), "
        f"Test={len(test_idx):,} ({y_te.sum():,} pos)"
    )

    # 1. TimeSeriesSplit CV Tuning on Train ONLY
    print("[Train] Tuning XGBoost via TimeSeriesSplit CV on Training data...")
    xgb_tuning = _tune_xgb_with_timeseries_cv(X_tr, y_tr, feature_set="enhanced")
    best_xgb_params = xgb_tuning["best_params"]
    print(f"[Train] Best XGB params (CV PR-AUC={xgb_tuning['best_cv_pr_auc']:.4f}): {best_xgb_params}")

    # 2. Baseline vs Enhanced Feature Set Comparison (evaluated on Chronological Validation)
    pos_w_tr = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))
    feat_comp_rows = []
    for fset_name, X_tr_f, X_va_f, X_te_f in [
        ("Baseline (Transaction-Only)", X_baseline.loc[train_idx], X_baseline.loc[val_idx], X_baseline.loc[test_idx]),
        ("Enhanced (+Causal History)", X_tr, X_va, X_te),
    ]:
        f_key = "baseline" if fset_name.startswith("Baseline") else "enhanced"
        pipe_fs = Pipeline(
            steps=[
                ("prep", build_feature_preprocessor(f_key, scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        **best_xgb_params,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_w_tr,
                        tree_method="hist",
                        eval_metric="aucpr",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe_fs.fit(X_tr_f, y_tr)
        va_prob = pipe_fs.predict_proba(X_va_f)[:, 1]
        opt_thr = select_optimal_threshold(y_va, va_prob)
        va_m = compute_classification_metrics(y_va, va_prob, threshold=opt_thr)
        te_prob = pipe_fs.predict_proba(X_te_f)[:, 1]
        te_m = compute_classification_metrics(y_te, te_prob, threshold=opt_thr)
        feat_comp_rows.append({"feature_set": fset_name, "split": "Validation", **va_m})
        feat_comp_rows.append({"feature_set": fset_name, "split": "Chronological Test", **te_m})
    pd.DataFrame(feat_comp_rows).to_csv(metrics_dir / "feature_set_comparison.csv", index=False)

    # 3. Experiment B: Chronological Training & Validation Selection across all 4 models
    print("[Exp B] Training 4 models on Chronological Train split...")
    chrono_models = _build_models(pos_w_tr, best_xgb_params)
    exp_results = []
    fitted_chrono = {}
    chrono_thresholds = {}
    chrono_test_probs = {}

    best_model_name = None
    best_val_pr_auc = -1.0

    for name, (pipe, _) in chrono_models.items():
        t_m0 = time.time()
        pipe.fit(X_tr, y_tr)
        va_prob = pipe.predict_proba(X_va)[:, 1]
        opt_thr = select_optimal_threshold(y_va, va_prob)
        va_metrics = compute_classification_metrics(y_va, va_prob, threshold=opt_thr)
        te_prob = pipe.predict_proba(X_te)[:, 1]
        te_metrics = compute_classification_metrics(y_te, te_prob, threshold=opt_thr)

        fitted_chrono[name] = pipe
        chrono_thresholds[name] = opt_thr
        chrono_test_probs[name] = te_prob

        exp_results.append(
            {
                "experiment": "B_Chronological",
                "split": "Validation",
                "model": name,
                "train_seconds": round(time.time() - t_m0, 2),
                **va_metrics,
            }
        )
        exp_results.append(
            {
                "experiment": "B_Chronological",
                "split": "Test",
                "model": name,
                "train_seconds": round(time.time() - t_m0, 2),
                **te_metrics,
            }
        )

        # Model selection strictly on Validation PR-AUC (never test set!)
        if va_metrics["pr_auc"] > best_val_pr_auc:
            best_val_pr_auc = va_metrics["pr_auc"]
            best_model_name = name

        print(
            f"  [Chrono] {name:20s} | Val PR-AUC={va_metrics['pr_auc']:.4f} | "
            f"Test PR-AUC={te_metrics['pr_auc']:.4f} | Test ROC-AUC={te_metrics['roc_auc']:.4f} | "
            f"F1={te_metrics['f1']:.4f} ({time.time() - t_m0:.1f}s)"
        )

    # 4. Experiment A: Stratified Random Split (exact same train/val/test sizes)
    print("[Exp A] Training 4 models on Stratified Random Split (same split sizes)...")
    n_total = len(df)
    all_idx = np.arange(n_total)
    rand_tr_idx, rand_rest_idx = train_test_split(
        all_idx,
        train_size=len(train_idx),
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
    rand_va_idx, rand_te_idx = train_test_split(
        rand_rest_idx,
        train_size=len(val_idx),
        stratify=y_all[rand_rest_idx],
        random_state=RANDOM_STATE,
    )

    X_r_tr, y_r_tr = X_enhanced.iloc[rand_tr_idx], y_all[rand_tr_idx]
    X_r_va, y_r_va = X_enhanced.iloc[rand_va_idx], y_all[rand_va_idx]
    X_r_te, y_r_te = X_enhanced.iloc[rand_te_idx], y_all[rand_te_idx]
    pos_w_r = float((len(y_r_tr) - y_r_tr.sum()) / max(y_r_tr.sum(), 1))

    rand_models = _build_models(pos_w_r, best_xgb_params)
    for name, (pipe, _) in rand_models.items():
        t_m0 = time.time()
        pipe.fit(X_r_tr, y_r_tr)
        va_prob = pipe.predict_proba(X_r_va)[:, 1]
        opt_thr = select_optimal_threshold(y_r_va, va_prob)
        va_metrics = compute_classification_metrics(y_r_va, va_prob, threshold=opt_thr)
        te_prob = pipe.predict_proba(X_r_te)[:, 1]
        te_metrics = compute_classification_metrics(y_r_te, te_prob, threshold=opt_thr)

        exp_results.append(
            {
                "experiment": "A_Random",
                "split": "Validation",
                "model": name,
                "train_seconds": round(time.time() - t_m0, 2),
                **va_metrics,
            }
        )
        exp_results.append(
            {
                "experiment": "A_Random",
                "split": "Test",
                "model": name,
                "train_seconds": round(time.time() - t_m0, 2),
                **te_metrics,
            }
        )
        print(
            f"  [Random] {name:20s} | Val PR-AUC={va_metrics['pr_auc']:.4f} | "
            f"Test PR-AUC={te_metrics['pr_auc']:.4f} | Test ROC-AUC={te_metrics['roc_auc']:.4f}"
        )

    exp_ab_df = pd.DataFrame(exp_results)
    exp_ab_df.to_csv(metrics_dir / "exp_a_random_vs_exp_b_chronological.csv", index=False)

    # 5. Experiment C: Sequential Temporal Windows across held-out Test period
    print("[Exp C] Evaluating temporal windows across Jan 27 – Jan 31...")
    test_meta = df.loc[test_idx, ["day"]].reset_index(drop=True)
    window_frames = []
    for name in chrono_models:
        wdf = evaluate_temporal_windows(
            df_meta=test_meta,
            y_true=y_te,
            y_prob=chrono_test_probs[name],
            threshold=chrono_thresholds[name],
            model_name=name,
            window_col="day",
        )
        window_frames.append(wdf)
    exp_c_df = pd.concat(window_frames, ignore_index=True)
    exp_c_df.to_csv(metrics_dir / "exp_c_temporal_windows.csv", index=False)

    # 6. Experiment D: Statistical Drift Detection (Val + 5 Test Windows vs Train Reference)
    print("[Exp D] Computing PSI, KS, and Chi-squared drift metrics...")
    eval_mask = df["day"].astype(str) > TRAIN_END_DAY
    feat_drift_df, win_drift_df = compute_window_drift_report(
        ref_features=X_tr,
        ref_labels=y_tr,
        target_features=X_enhanced.loc[eval_mask],
        target_labels=y_all[eval_mask],
        window_series=df.loc[eval_mask, "day"],
        numeric_cols=ENHANCED_NUM_FEATURES,
        categorical_cols=ENHANCED_CAT_FEATURES,
    )
    feat_drift_df.to_csv(metrics_dir / "exp_d_feature_drift.csv", index=False)
    win_drift_df.to_csv(metrics_dir / "exp_d_window_drift_summary.csv", index=False)

    # 7. Save Best Chronological Pipeline + Dedicated Interactive Prediction Pipeline
    best_pipe = fitted_chrono[best_model_name]
    joblib.dump(best_pipe, models_dir / "best_chronological_pipeline.joblib", compress=3)

    print("[Train] Training interactive single/batch transaction XGBoost pipeline...")
    raw_inter = df[INTERACTIVE_RAW_COLUMNS]
    inter_pipe = Pipeline(
        steps=[
            ("prep", build_interactive_preprocessor(scale_numeric=False)),
            (
                "clf",
                XGBClassifier(
                    **best_xgb_params,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=pos_w_tr,
                    tree_method="hist",
                    eval_metric="aucpr",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    inter_pipe.fit(raw_inter.loc[train_idx], y_tr)
    inter_va_prob = inter_pipe.predict_proba(raw_inter.loc[val_idx])[:, 1]
    inter_thr = select_optimal_threshold(y_va, inter_va_prob)
    inter_va_m = compute_classification_metrics(y_va, inter_va_prob, threshold=inter_thr)
    inter_te_prob = inter_pipe.predict_proba(raw_inter.loc[test_idx])[:, 1]
    inter_te_m = compute_classification_metrics(y_te, inter_te_prob, threshold=inter_thr)
    joblib.dump(inter_pipe, models_dir / "interactive_xgb_pipeline.joblib", compress=3)

    # Save metadata & config
    metadata = {
        "dataset_name": DATASET_NAME,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_end_day": TRAIN_END_DAY,
        "val_end_day": VAL_END_DAY,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "best_chronological_model": best_model_name,
        "best_chronological_threshold": float(chrono_thresholds[best_model_name]),
        "best_xgb_params": best_xgb_params,
        "xgb_timeseries_cv": xgb_tuning["cv_trials"],
        "interactive_schema_columns": INTERACTIVE_RAW_COLUMNS,
        "interactive_threshold": float(inter_thr),
        "interactive_val_metrics": inter_va_m,
        "interactive_test_metrics": inter_te_m,
        "enhanced_numeric_features": ENHANCED_NUM_FEATURES,
        "enhanced_categorical_features": ENHANCED_CAT_FEATURES,
        "total_training_pipeline_seconds": round(time.time() - t0, 2),
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # 8. Generate Figures 09 - 14
    _generate_experiment_figures(
        exp_ab_df=exp_ab_df,
        exp_c_df=exp_c_df,
        feat_drift_df=feat_drift_df,
        win_drift_df=win_drift_df,
        best_model_name=best_model_name,
        figures_dir=figures_dir,
    )

    print(f"[Train] All training & Experiments A–D finished in {time.time() - t0:.1f}s.")
    return metadata


def _generate_experiment_figures(
    exp_ab_df: pd.DataFrame,
    exp_c_df: pd.DataFrame,
    feat_drift_df: pd.DataFrame,
    win_drift_df: pd.DataFrame,
    best_model_name: str,
    figures_dir: Path,
) -> None:
    # 09. Random vs Chronological Test PR-AUC & ROC-AUC
    test_ab = exp_ab_df[exp_ab_df["split"] == "Test"].copy()
    test_ab["Split Type"] = test_ab["experiment"].map(
        {"A_Random": "Exp A: Random Split", "B_Chronological": "Exp B: Chronological Split"}
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=test_ab, x="model", y="pr_auc", hue="Split Type", ax=ax1, palette=[CYAN_ACCENT, RED_ACCENT])
    ax1.set_title("PR-AUC: Random vs. Chronological Test", fontweight="bold")
    ax1.set_ylabel("PR-AUC (Average Precision)")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", linestyle="--")

    sns.barplot(data=test_ab, x="model", y="roc_auc", hue="Split Type", ax=ax2, palette=[CYAN_ACCENT, RED_ACCENT])
    ax2.set_title("ROC-AUC: Random vs. Chronological Test", fontweight="bold")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", linestyle="--")
    fig.tight_layout()
    fig.savefig(figures_dir / "09_random_vs_chronological.png", dpi=150)
    plt.close(fig)

    # 10. Chronological Model Comparison (Precision, Recall, F1, PR-AUC)
    chrono_test = test_ab[test_ab["experiment"] == "B_Chronological"]
    melted = chrono_test.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "pr_auc", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10.5, 5))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Chronological Test Performance Across Models (Jan 27 – Jan 31)", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--")
    fig.tight_layout()
    fig.savefig(figures_dir / "10_chronological_model_comparison.png", dpi=150)
    plt.close(fig)

    # 11. Experiment C: Temporal Window Performance across Jan 27–31
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for mdl in exp_c_df["model"].unique():
        sub = exp_c_df[exp_c_df["model"] == mdl]
        ax1.plot(sub["window"], sub["pr_auc"], marker="o", linewidth=2, label=mdl)
        ax2.plot(sub["window"], sub["recall"], marker="s", linewidth=2, label=mdl)
    ax1.set_title("PR-AUC Across Sequential Test Windows", fontweight="bold")
    ax1.set_ylabel("PR-AUC")
    ax1.tick_params(axis="x", rotation=25)
    ax1.grid(True, linestyle="--")
    ax1.legend()

    ax2.set_title("Recall Across Sequential Test Windows", fontweight="bold")
    ax2.set_ylabel("Recall")
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(True, linestyle="--")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "11_temporal_window_degradation.png", dpi=150)
    plt.close(fig)

    # 12. Confusion Matrix of Best Chronological Model
    best_row = chrono_test[chrono_test["model"] == best_model_name].iloc[0]
    cm = np.array([[best_row["tn"], best_row["fp"]], [best_row["fn"], best_row["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",",
        cmap="Blues",
        xticklabels=["Pred Genuine", "Pred Laundering"],
        yticklabels=["Actual Genuine", "Actual Laundering"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name} (Chronological Test)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "12_best_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 13. Drift PSI Heatmap across windows
    piv = feat_drift_df.pivot(index="feature", columns="window", values="psi")
    top_feats = piv.max(axis=1).sort_values(ascending=False).head(15).index
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sns.heatmap(piv.loc[top_feats], annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
    ax.set_title("Top 15 Features by Population Stability Index (PSI) Over Time", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "13_drift_psi_heatmap.png", dpi=150)
    plt.close(fig)

    # 14. Drift vs Model Performance Overlay
    best_win = exp_c_df[exp_c_df["model"] == best_model_name]
    merged = pd.merge(best_win, win_drift_df, on="window", how="inner")
    fig, ax1 = plt.subplots(figsize=(9.5, 4.8))
    ax2 = ax1.twinx()
    ax1.plot(merged["window"], merged["pr_auc"], color=CYAN_ACCENT, marker="o", linewidth=2.2, label=f"{best_model_name} PR-AUC")
    ax2.plot(merged["window"], merged["max_psi"], color=AMBER_ACCENT, marker="^", linewidth=2.2, linestyle="--", label="Max Feature PSI")
    ax1.set_title(f"Covariate Drift (Max PSI) vs. {best_model_name} PR-AUC", fontweight="bold")
    ax1.set_ylabel("PR-AUC", color=CYAN_ACCENT)
    ax2.set_ylabel("Max PSI", color=AMBER_ACCENT)
    ax1.tick_params(axis="x", rotation=20)
    ax1.grid(True, linestyle="--")
    fig.tight_layout()
    fig.savefig(figures_dir / "14_drift_vs_performance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_all_training_and_experiments()
