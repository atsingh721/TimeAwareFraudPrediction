"""Model evaluation metrics, threshold selection (validation-only), and curve helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.0,
) -> float:
    """Select probability threshold maximizing F-beta score on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    denom = (beta**2) * p + r
    f_scores = np.divide(
        (1 + beta**2) * p * r,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute comprehensive imbalanced classification metrics."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = int(len(y_true))
    positives = int(y_true.sum())

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true, y_prob)) if 0 < positives < total else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if positives > 0 else float("nan")

    return {
        "total_count": total,
        "positive_count": positives,
        "positive_rate_pct": float((positives / total) * 100.0) if total > 0 else 0.0,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": fpr,
        "fnr": fnr,
    }


def evaluate_temporal_windows(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
    window_col: str = "day",
) -> pd.DataFrame:
    """Evaluate predictions sequentially across discrete time windows without shuffling."""
    rows = []
    for window_val in sorted(df_meta[window_col].astype(str).unique()):
        mask = (df_meta[window_col].astype(str) == window_val).to_numpy()
        metrics = compute_classification_metrics(y_true[mask], y_prob[mask], threshold=threshold)
        metrics["model"] = model_name
        metrics["window"] = window_val
        rows.append(metrics)
    return pd.DataFrame(rows)
