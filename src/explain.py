"""Explainable AI (SHAP) module for global feature importance and local explanations."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import DMatrix

from src.config import FIGURES_DIR, METRICS_DIR, ML_DATASET_PARQUET, MODELS_DIR
from src.features import engineer_transaction_features
from src.train import TRAIN_END_DAY, VAL_END_DAY, load_modeling_dataframe


def _compute_tree_shap_values(xgb_clf, X_transformed: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute exact TreeSHAP values using shap.TreeExplainer with native XGBoost fallback."""
    try:
        explainer = shap.TreeExplainer(xgb_clf)
        sv = explainer.shap_values(X_transformed)
        if isinstance(sv, list):
            sv = sv[1]
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.ravel(base)[-1])
        else:
            base = float(base)
        return np.asarray(sv, dtype=np.float64), base
    except Exception:
        booster = xgb_clf.get_booster()
        contribs = booster.predict(DMatrix(X_transformed), pred_contribs=True)
        return contribs[:, :-1].astype(np.float64), float(contribs[0, -1])


def generate_global_shap_artifacts(
    parquet_path: Path = ML_DATASET_PARQUET,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
    sample_size: int = 3000,
) -> pd.DataFrame:
    """Compute global SHAP importance and generate summary & local case figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    pipe = joblib.load(models_dir / "best_chronological_pipeline.joblib")
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    df = load_modeling_dataframe(parquet_path)
    test_df = df[df["day"].astype(str) > VAL_END_DAY].reset_index(drop=True)
    X_test_eng = engineer_transaction_features(test_df, include_causal_history=True)
    y_test = test_df["Is Laundering"].to_numpy(dtype=np.int8)

    # Stratified sample from chronological test set (include positives + negatives for clear SHAP view)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    rng = np.random.default_rng(42)
    n_pos = min(len(pos_idx), sample_size // 2)
    n_neg = min(len(neg_idx), sample_size - n_pos)
    sel_idx = np.concatenate(
        [
            rng.choice(pos_idx, size=n_pos, replace=False),
            rng.choice(neg_idx, size=n_neg, replace=False),
        ]
    )
    X_sub = X_test_eng.iloc[sel_idx].reset_index(drop=True)
    X_trans = prep.transform(X_sub)
    feature_names = list(prep.get_feature_names_out())

    # If model is tree-based (XGBoost / RF / DT) use TreeSHAP; else LinearExplainer
    if hasattr(clf, "get_booster") or hasattr(clf, "estimators_") or hasattr(clf, "tree_"):
        shap_vals, base_val = _compute_tree_shap_values(clf, X_trans)
    else:
        explainer = shap.LinearExplainer(clf, X_trans)
        shap_vals = np.asarray(explainer.shap_values(X_trans), dtype=np.float64)
        base_val = float(explainer.expected_value)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_shap = np.mean(shap_vals, axis=0)
    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": mean_abs_shap,
                "mean_signed_shap": mean_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(metrics_dir / "shap_global_importance.csv", index=False)

    # Beeswarm summary plot
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(
        shap_vals,
        features=X_trans,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Summary Plot — Top 15 Drivers of Predicted Risk", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "16_shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Bar plot of top 15 features
    top15 = imp_df.head(15).iloc[::-1]
    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#F8FAFC",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top15["feature"], top15["mean_abs_shap"], color="#3B82F6")
    ax.set_title("Global Feature Importance (Mean |SHAP Value|)", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds / Margin)")
    ax.grid(axis="x", linestyle="--", color="#334155", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "17_shap_global_bar.png", dpi=150)
    plt.close(fig)

    # Individual high-risk transaction waterfall explanation
    probs = clf.predict_proba(X_trans)[:, 1]
    top_risk_pos = int(np.argmax(probs))
    row_shap = shap_vals[top_risk_pos]
    top_k_idx = np.argsort(np.abs(row_shap))[-10:][::-1]
    case_payload = {
        "predicted_probability": float(probs[top_risk_pos]),
        "actual_label": int(y_test[sel_idx[top_risk_pos]]),
        "base_value": float(base_val),
        "top_contributions": [
            {
                "feature": feature_names[i],
                "feature_value": float(X_trans[top_risk_pos, i]),
                "shap_value": float(row_shap[i]),
            }
            for i in top_k_idx
        ],
    }
    (metrics_dir / "shap_sample_case.json").write_text(json.dumps(case_payload, indent=2))

    # Plot local explanation chart
    case_df = pd.DataFrame(case_payload["top_contributions"]).iloc[::-1]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in case_df["shap_value"]]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.barh(case_df["feature"], case_df["shap_value"], color=colors)
    ax.axvline(0, color="#CBD5E1", linewidth=1)
    ax.set_title(
        f"Individual High-Risk Transaction Explanation (Pred Prob = {case_payload['predicted_probability']:.3f})",
        fontweight="bold",
    )
    ax.set_xlabel("SHAP Contribution (+ increases risk, - decreases risk)")
    ax.grid(axis="x", linestyle="--", color="#334155", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "18_shap_individual_case.png", dpi=150)
    plt.close(fig)

    return imp_df


def explain_interactive_row(
    interactive_pipe,
    raw_row_df: pd.DataFrame,
    top_k: int = 8,
) -> list[dict]:
    """Return top-k SHAP contributions for a single interactive prediction input."""
    prep = interactive_pipe.named_steps["prep"]
    clf = interactive_pipe.named_steps["clf"]
    X_trans = prep.transform(raw_row_df)
    feature_names = list(prep.named_steps["ct"].get_feature_names_out())

    shap_vals, _ = _compute_tree_shap_values(clf, X_trans)
    row_sv = shap_vals[0]
    top_idx = np.argsort(np.abs(row_sv))[-top_k:][::-1]
    return [
        {
            "feature": feature_names[i],
            "transformed_value": float(X_trans[0, i]),
            "shap_contribution": float(row_sv[i]),
            "direction": "Increases Risk" if row_sv[i] > 0 else "Decreases Risk",
        }
        for i in top_idx
    ]


if __name__ == "__main__":
    imp = generate_global_shap_artifacts()
    print("Top 10 SHAP features:")
    print(imp.head(10).to_string(index=False))
