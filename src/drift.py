"""Statistical covariate drift and label-shift detection (Experiment D).

Implements:
- Population Stability Index (PSI) for numeric and categorical features
- Two-sample Kolmogorov-Smirnov (KS) test for numeric features
- Chi-squared homogeneity test & Total Variation Distance (TVD) for categoricals
- Explicit separation of feature drift, label distribution change, and model decay
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.config import CHI2_ALPHA, KS_ALPHA, PSI_HIGH_THRESHOLD, PSI_LOW_THRESHOLD

EPS = 1e-6


def calculate_numeric_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calculate PSI using quantile bin edges computed strictly from expected (reference)."""
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(bin_edges) < 3:
        # Degenerate constant or near-constant feature: compare exact equality vs rest
        val = float(np.median(exp_clean))
        exp_pct = np.array([np.mean(exp_clean == val), np.mean(exp_clean != val)])
        act_pct = np.array([np.mean(act_clean == val), np.mean(act_clean != val)])
    else:
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
        act_counts, _ = np.histogram(act_clean, bins=bin_edges)
        exp_pct = exp_counts / max(len(exp_clean), 1)
        act_pct = act_counts / max(len(act_clean), 1)

    exp_pct = np.clip(exp_pct, EPS, 1.0)
    act_pct = np.clip(act_pct, EPS, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def calculate_categorical_drift(
    expected: pd.Series,
    actual: pd.Series,
) -> dict[str, float]:
    """Compute PSI, Total Variation Distance, and Chi-squared p-value for categoricals."""
    exp_vc = expected.astype(str).value_counts()
    act_vc = actual.astype(str).value_counts()
    cats = sorted(set(exp_vc.index).union(set(act_vc.index)))

    exp_counts = np.array([exp_vc.get(c, 0) for c in cats], dtype=np.float64)
    act_counts = np.array([act_vc.get(c, 0) for c in cats], dtype=np.float64)

    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1.0), EPS, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1.0), EPS, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    tvd = float(0.5 * np.sum(np.abs(act_pct - exp_pct)))

    contingency = np.vstack([exp_counts, act_counts])
    # Filter zero-sum columns for chi2 stability
    nonzero_cols = contingency.sum(axis=0) > 0
    if nonzero_cols.sum() >= 2:
        chi2_stat, p_val, _, _ = chi2_contingency(contingency[:, nonzero_cols])
    else:
        chi2_stat, p_val = 0.0, 1.0

    return {
        "psi": psi,
        "tvd": tvd,
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_val),
    }


def classify_psi_status(psi: float) -> str:
    if psi >= PSI_HIGH_THRESHOLD:
        return "Significant Drift"
    if psi >= PSI_LOW_THRESHOLD:
        return "Moderate Shift"
    return "Stable"


def compute_window_drift_report(
    ref_features: pd.DataFrame,
    ref_labels: np.ndarray,
    target_features: pd.DataFrame,
    target_labels: np.ndarray,
    window_series: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate feature drift and label shift across sequential evaluation windows."""
    feature_rows = []
    summary_rows = []
    ref_pos_rate = float(np.mean(ref_labels)) * 100.0

    # Subsample reference arrays deterministically if huge for fast KS tests
    rng = np.random.default_rng(42)
    ref_n = len(ref_features)
    ref_idx = rng.choice(ref_n, size=min(ref_n, 200_000), replace=False) if ref_n > 200_000 else np.arange(ref_n)
    ref_sub = ref_features.iloc[ref_idx]

    windows = sorted(window_series.astype(str).unique())
    for win in windows:
        mask = (window_series.astype(str) == win).to_numpy()
        win_df = target_features.loc[mask]
        win_y = target_labels[mask]

        win_n = len(win_df)
        win_idx = rng.choice(win_n, size=min(win_n, 100_000), replace=False) if win_n > 100_000 else np.arange(win_n)
        win_sub = win_df.iloc[win_idx]

        psi_values = []
        drifted_features = 0

        for col in numeric_cols:
            exp_arr = pd.to_numeric(ref_sub[col], errors="coerce").to_numpy(dtype=np.float64)
            act_arr = pd.to_numeric(win_sub[col], errors="coerce").to_numpy(dtype=np.float64)
            psi = calculate_numeric_psi(exp_arr, act_arr)
            exp_clean = exp_arr[~np.isnan(exp_arr)]
            act_clean = act_arr[~np.isnan(act_arr)]
            if len(exp_clean) > 0 and len(act_clean) > 0:
                ks_stat, ks_p = ks_2samp(exp_clean, act_clean)
            else:
                ks_stat, ks_p = 0.0, 1.0
            status = classify_psi_status(psi)
            if psi >= PSI_HIGH_THRESHOLD:
                drifted_features += 1
            psi_values.append(psi)
            feature_rows.append(
                {
                    "window": win,
                    "feature": col,
                    "feature_type": "numeric",
                    "psi": psi,
                    "psi_status": status,
                    "ks_stat": float(ks_stat),
                    "p_value": float(ks_p),
                    "significant_stat_test": bool(ks_p < KS_ALPHA),
                    "tvd": np.nan,
                }
            )

        for col in categorical_cols:
            res = calculate_categorical_drift(ref_sub[col], win_sub[col])
            psi = res["psi"]
            status = classify_psi_status(psi)
            if psi >= PSI_HIGH_THRESHOLD:
                drifted_features += 1
            psi_values.append(psi)
            feature_rows.append(
                {
                    "window": win,
                    "feature": col,
                    "feature_type": "categorical",
                    "psi": psi,
                    "psi_status": status,
                    "ks_stat": np.nan,
                    "p_value": res["p_value"],
                    "significant_stat_test": bool(res["p_value"] < CHI2_ALPHA),
                    "tvd": res["tvd"],
                }
            )

        win_pos_rate = float(np.mean(win_y)) * 100.0
        summary_rows.append(
            {
                "window": win,
                "window_tx_count": int(win_n),
                "ref_positive_rate_pct": ref_pos_rate,
                "window_positive_rate_pct": win_pos_rate,
                "label_rate_delta_pct_pts": win_pos_rate - ref_pos_rate,
                "mean_psi": float(np.mean(psi_values)) if psi_values else 0.0,
                "max_psi": float(np.max(psi_values)) if psi_values else 0.0,
                "num_significant_psi_features": int(drifted_features),
            }
        )

    return pd.DataFrame(feature_rows), pd.DataFrame(summary_rows)
