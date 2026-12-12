"""Leakage-safe feature engineering definitions and transformers.

Defines three explicit, documented feature schemas:
1. INTERACTIVE_RAW_COLUMNS: Transaction-level fields enterable in the UI/CSV.
2. BASELINE_NUM_FEATURES / BASELINE_CAT_FEATURES: Derived purely from single-transaction attributes.
3. ENHANCED_NUM_FEATURES / ENHANCED_CAT_FEATURES: Baseline + strictly causal prior-history
   account/bank velocity aggregates + training-fit bank frequency features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import CURRENCIES, PAYMENT_FORMATS

INTERACTIVE_RAW_COLUMNS = [
    "Amount Paid",
    "Amount Received",
    "Payment Currency",
    "Receiving Currency",
    "Payment Format",
    "hour",
    "day_of_week",
    "is_same_bank",
    "is_self_account",
]

BASELINE_NUM_FEATURES = [
    "log_amount_paid",
    "log_amount_received",
    "log_amount_diff",
    "amount_ratio",
    "amount_received_missing",
    "amount_paid_missing",
    "is_cross_currency",
    "is_same_bank",
    "is_self_account",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
]

BASELINE_CAT_FEATURES = [
    "Payment Format",
    "Payment Currency",
    "Receiving Currency",
]

CAUSAL_HISTORY_NUM_FEATURES = [
    "log_from_acct_prior_tx",
    "from_acct_prior_avg_amt_log",
    "from_acct_amt_vs_prior_avg",
    "has_prior_from_tx",
    "log_from_acct_secs_since_last",
    "log_to_acct_prior_tx",
    "to_acct_prior_avg_amt_log",
    "log_from_bank_prior_tx",
    "log_to_bank_prior_tx",
]

ENHANCED_NUM_FEATURES = BASELINE_NUM_FEATURES + CAUSAL_HISTORY_NUM_FEATURES
ENHANCED_CAT_FEATURES = BASELINE_CAT_FEATURES

FEATURE_DOCUMENTATION = {
    "log_amount_paid": "log1p(Amount Paid); compresses extreme right-skewed transfer amounts.",
    "log_amount_received": "log1p(Amount Received); compresses received amount scale.",
    "log_amount_diff": "log_amount_paid - log_amount_received; detects FX/fee discrepancies.",
    "amount_ratio": "Amount Paid / (Amount Received + 1e-3), clipped [0, 100]; captures conversion anomalies.",
    "amount_received_missing": "Binary indicator for missing Amount Received ((null) in raw data).",
    "amount_paid_missing": "Binary indicator for missing Amount Paid ((null) in raw data).",
    "is_cross_currency": "1 if Payment Currency != Receiving Currency, else 0.",
    "is_same_bank": "1 if From Bank == To Bank (intra-bank transfer), else 0.",
    "is_self_account": "1 if From Account == To Account (self-transfer / wash pattern), else 0.",
    "hour_sin": "sin(2*pi*hour/24); cyclical hour-of-day encoding.",
    "hour_cos": "cos(2*pi*hour/24); cyclical hour-of-day encoding.",
    "day_of_week": "Day of week (0=Monday .. 6=Sunday) derived from Timestamp.",
    "is_weekend": "1 if Saturday or Sunday, else 0.",
    "log_from_acct_prior_tx": "log1p of strictly prior outgoing transactions from From Account.",
    "from_acct_prior_avg_amt_log": "log1p of historical average Amount Paid by From Account prior to t.",
    "from_acct_amt_vs_prior_avg": "Ratio of current Amount Paid to historical account average (1.0 if unseen).",
    "has_prior_from_tx": "1 if From Account has at least 1 prior transaction before timestamp t.",
    "log_from_acct_secs_since_last": "log1p(seconds since From Account's previous transaction), 0 if first seen.",
    "log_to_acct_prior_tx": "log1p of strictly prior incoming transactions to To Account.",
    "to_acct_prior_avg_amt_log": "log1p of historical average Amount Received by To Account prior to t.",
    "log_from_bank_prior_tx": "log1p of strictly prior outgoing transactions from From Bank.",
    "log_to_bank_prior_tx": "log1p of strictly prior incoming transactions to To Bank.",
}


def engineer_transaction_features(
    df: pd.DataFrame,
    include_causal_history: bool = True,
) -> pd.DataFrame:
    """Create leakage-safe single-transaction and optional causal-history features.

    Does not fit any target- or distribution-dependent statistics; all transformations
    are row-wise functions of single-transaction fields and precomputed strictly-prior
    historical counters.
    """
    out = pd.DataFrame(index=df.index)

    amt_paid = pd.to_numeric(df["Amount Paid"], errors="coerce").astype(np.float64)
    amt_rec = pd.to_numeric(df["Amount Received"], errors="coerce").astype(np.float64)

    out["amount_paid_missing"] = amt_paid.isna().astype(np.float32)
    out["amount_received_missing"] = amt_rec.isna().astype(np.float32)

    paid_pos = np.maximum(amt_paid.fillna(0.0), 0.0)
    rec_pos = np.maximum(amt_rec.fillna(0.0), 0.0)

    out["log_amount_paid"] = np.log1p(paid_pos).astype(np.float32)
    out["log_amount_received"] = np.log1p(rec_pos).astype(np.float32)
    out["log_amount_diff"] = (out["log_amount_paid"] - out["log_amount_received"]).astype(
        np.float32
    )
    out["amount_ratio"] = np.clip(paid_pos / (rec_pos + 1e-3), 0.0, 100.0).astype(
        np.float32
    )

    pay_curr = df["Payment Currency"].astype(str)
    rec_curr = df["Receiving Currency"].astype(str)
    out["is_cross_currency"] = (pay_curr != rec_curr).astype(np.float32)

    if "is_same_bank" in df.columns:
        out["is_same_bank"] = pd.to_numeric(df["is_same_bank"], errors="coerce").fillna(0).astype(
            np.float32
        )
    elif "From Bank" in df.columns and "To Bank" in df.columns:
        out["is_same_bank"] = (df["From Bank"].astype(str) == df["To Bank"].astype(str)).astype(
            np.float32
        )
    else:
        out["is_same_bank"] = np.float32(0.0)

    if "is_self_account" in df.columns:
        out["is_self_account"] = pd.to_numeric(df["is_self_account"], errors="coerce").fillna(0).astype(
            np.float32
        )
    elif "From Account" in df.columns and "To Account" in df.columns:
        out["is_self_account"] = (
            df["From Account"].astype(str) == df["To Account"].astype(str)
        ).astype(np.float32)
    else:
        out["is_self_account"] = np.float32(0.0)

    hour = pd.to_numeric(df["hour"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    dow = pd.to_numeric(df["day_of_week"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["day_of_week"] = dow.astype(np.float32)
    out["is_weekend"] = (dow >= 5).astype(np.float32)

    # Categoricals preserved as clean strings
    out["Payment Format"] = df["Payment Format"].astype(str)
    out["Payment Currency"] = pay_curr
    out["Receiving Currency"] = rec_curr

    if include_causal_history:
        fa_cnt = pd.to_numeric(df["from_acct_prior_tx_count"], errors="coerce").fillna(0).to_numpy(
            dtype=np.float64
        )
        fa_avg = pd.to_numeric(df["from_acct_prior_avg_amt"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        secs_last = pd.to_numeric(df["from_acct_secs_since_last_tx"], errors="coerce").fillna(-1.0).to_numpy(
            dtype=np.float64
        )
        ta_cnt = pd.to_numeric(df["to_acct_prior_tx_count"], errors="coerce").fillna(0).to_numpy(
            dtype=np.float64
        )
        ta_avg = pd.to_numeric(df["to_acct_prior_avg_amt"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        fb_cnt = pd.to_numeric(df["from_bank_prior_tx_count"], errors="coerce").fillna(0).to_numpy(
            dtype=np.float64
        )
        tb_cnt = pd.to_numeric(df["to_bank_prior_tx_count"], errors="coerce").fillna(0).to_numpy(
            dtype=np.float64
        )

        has_prior = (fa_cnt > 0).astype(np.float32)
        out["has_prior_from_tx"] = has_prior
        out["log_from_acct_prior_tx"] = np.log1p(np.maximum(fa_cnt, 0.0)).astype(np.float32)
        out["from_acct_prior_avg_amt_log"] = np.where(
            np.isnan(fa_avg), np.nan, np.log1p(np.maximum(fa_avg, 0.0))
        ).astype(np.float32)
        ratio_prior = np.where(
            np.isnan(fa_avg) | (fa_avg <= 0),
            1.0,
            np.clip(paid_pos / (fa_avg + 1e-3), 0.0, 100.0),
        )
        out["from_acct_amt_vs_prior_avg"] = ratio_prior.astype(np.float32)
        out["log_from_acct_secs_since_last"] = np.where(
            secs_last >= 0, np.log1p(np.maximum(secs_last, 0.0)), 0.0
        ).astype(np.float32)

        out["log_to_acct_prior_tx"] = np.log1p(np.maximum(ta_cnt, 0.0)).astype(np.float32)
        out["to_acct_prior_avg_amt_log"] = np.where(
            np.isnan(ta_avg), np.nan, np.log1p(np.maximum(ta_avg, 0.0))
        ).astype(np.float32)

        out["log_from_bank_prior_tx"] = np.log1p(np.maximum(fb_cnt, 0.0)).astype(np.float32)
        out["log_to_bank_prior_tx"] = np.log1p(np.maximum(tb_cnt, 0.0)).astype(np.float32)

        ordered_cols = ENHANCED_NUM_FEATURES + ENHANCED_CAT_FEATURES
    else:
        ordered_cols = BASELINE_NUM_FEATURES + BASELINE_CAT_FEATURES

    return out[ordered_cols]


class InteractiveFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer turning raw interactive transaction rows into baseline features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_transaction_features(X, include_causal_history=False)


class TrainFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Fits category frequency mapping strictly on training data to avoid leakage."""

    def __init__(self, columns: tuple[str, ...] = ("from_bank_id", "to_bank_id")):
        self.columns = columns
        self.freq_maps_: dict[str, dict] = {}
        self.default_val_: float = 0.0

    def fit(self, X: pd.DataFrame, y=None):
        n = max(len(X), 1)
        self.default_val_ = float(np.log1p(0.0))
        self.freq_maps_ = {}
        for col in self.columns:
            vc = X[col].value_counts()
            self.freq_maps_[col] = {k: float(np.log1p(v)) for k, v in vc.items()}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols_out = []
        for col in self.columns:
            fmap = self.freq_maps_[col]
            mapped = X[col].map(fmap).fillna(self.default_val_).to_numpy(dtype=np.float32)
            cols_out.append(mapped)
        return np.column_stack(cols_out)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_train_log_freq" for c in self.columns])


def normalize_raw_batch_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either raw IBM AML CSV columns or interactive-schema CSV columns."""
    out = df.copy()
    if "Timestamp" in out.columns and ("hour" not in out.columns or "day_of_week" not in out.columns):
        ts = pd.to_datetime(out["Timestamp"], errors="coerce")
        out["hour"] = ts.dt.hour.fillna(12).astype(np.int32)
        out["day_of_week"] = ts.dt.day_of_week.fillna(0).astype(np.int32)

    if "is_same_bank" not in out.columns:
        if "From Bank" in out.columns and "To Bank" in out.columns:
            out["is_same_bank"] = (
                out["From Bank"].astype(str) == out["To Bank"].astype(str)
            ).astype(np.int8)
        else:
            out["is_same_bank"] = 0

    if "is_self_account" not in out.columns:
        if "From Account" in out.columns and "To Account" in out.columns:
            out["is_self_account"] = (
                out["From Account"].astype(str) == out["To Account"].astype(str)
            ).astype(np.int8)
        else:
            out["is_self_account"] = 0

    required = set(INTERACTIVE_RAW_COLUMNS)
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(
            f"Input data is missing required prediction columns: {missing}. "
            f"Expected either interactive schema {INTERACTIVE_RAW_COLUMNS} "
            "or raw IBM AML format including Timestamp, From/To Bank, From/To Account."
        )

    # Validate categorical values softly via unknown handling in OneHotEncoder,
    # while checking numeric columns parse validly.
    for num_col in ("Amount Paid", "Amount Received", "hour", "day_of_week"):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    out["Payment Format"] = out["Payment Format"].fillna("Unknown").astype(str)
    out["Payment Currency"] = out["Payment Currency"].fillna("Unknown").astype(str)
    out["Receiving Currency"] = out["Receiving Currency"].fillna("Unknown").astype(str)
    return out[INTERACTIVE_RAW_COLUMNS]


def get_known_categories() -> dict[str, list[str]]:
    return {
        "Payment Format": list(PAYMENT_FORMATS),
        "Payment Currency": list(CURRENCIES),
        "Receiving Currency": list(CURRENCIES),
    }
