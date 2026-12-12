"""Tests for dataset validation, missing values, feature engineering, chronological splits, and leakage prevention."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_validation import DatasetNotFoundError, validate_raw_dataset_file
from src.features import (
    BASELINE_CAT_FEATURES,
    BASELINE_NUM_FEATURES,
    ENHANCED_NUM_FEATURES,
    INTERACTIVE_RAW_COLUMNS,
    engineer_transaction_features,
    normalize_raw_batch_dataframe,
)
from src.preprocessing import build_feature_preprocessor, build_interactive_preprocessor
from src.train import TRAIN_END_DAY, VAL_END_DAY, split_chronological


def _make_sample_df(n: int = 12) -> pd.DataFrame:
    days = ["2019-01-05"] * 4 + ["2019-01-23"] * 4 + ["2019-01-29"] * 4
    epochs = [1546646400 + i * 3600 for i in range(4)] + [
        1548201600 + i * 3600 for i in range(4)
    ] + [1548720000 + i * 3600 for i in range(4)]
    return pd.DataFrame(
        {
            "epoch_sec": epochs[:n],
            "day": days[:n],
            "hour": [10, 12, 14, 16] * 3,
            "day_of_week": [5, 5, 5, 5, 2, 2, 2, 2, 1, 1, 1, 1],
            "from_bank_id": [100, 100, 200, 100] * 3,
            "from_acct_id": [1, 1, 2, 1] * 3,
            "to_bank_id": [300, 100, 400, 300] * 3,
            "to_acct_id": [9, 1, 8, 9] * 3,
            "Amount Received": [50.0, np.nan, 120.0, 20.0] * 3,
            "Receiving Currency": ["US Dollar", "Euro", "US Dollar", "Bitcoin"] * 3,
            "Amount Paid": [50.0, 100.0, np.nan, 20.0] * 3,
            "Payment Currency": ["US Dollar", "US Dollar", "US Dollar", "Bitcoin"] * 3,
            "Payment Format": ["Credit Card", "ACH", "Wire", "Cash"] * 3,
            "is_cross_currency": [0, 1, 0, 0] * 3,
            "is_same_bank": [0, 1, 0, 0] * 3,
            "is_self_account": [0, 1, 0, 0] * 3,
            "from_acct_prior_tx_count": [0, 1, 0, 2, 3, 4, 1, 5, 6, 7, 2, 8],
            "from_acct_prior_avg_amt": [np.nan, 50.0, np.nan, 75.0, 60.0, 65.0, 120.0, 70.0, 72.0, 74.0, 90.0, 75.0],
            "from_acct_secs_since_last_tx": [-1.0, 3600.0, -1.0, 7200.0, 86400.0, 3600.0, 86400.0, 3600.0, 86400.0, 3600.0, 86400.0, 3600.0],
            "to_acct_prior_tx_count": [0, 0, 0, 1, 2, 1, 1, 3, 4, 2, 2, 5],
            "to_acct_prior_avg_amt": [np.nan, np.nan, np.nan, 50.0, 40.0, 100.0, 120.0, 35.0, 38.0, 90.0, 110.0, 40.0],
            "from_bank_prior_tx_count": list(range(12)),
            "to_bank_prior_tx_count": list(range(12)),
            "Is Laundering": [0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
        }
    )


def test_missing_dataset_raises_actionable_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_raw_dataset_file(tmp_path / "missing_file.bz2")


def test_missing_values_and_feature_engineering():
    df = _make_sample_df()
    feats = engineer_transaction_features(df, include_causal_history=True)
    assert list(feats.columns[: len(BASELINE_NUM_FEATURES)]) == BASELINE_NUM_FEATURES
    assert feats["amount_received_missing"].sum() == 3
    assert feats["amount_paid_missing"].sum() == 3
    for col in ENHANCED_NUM_FEATURES:
        assert col in feats.columns


def test_preprocessing_fit_transform_consistency_and_unseen_categories():
    df = _make_sample_df()
    feats = engineer_transaction_features(df, include_causal_history=True)
    train_idx, val_idx, test_idx = split_chronological(df)

    prep = build_feature_preprocessor("enhanced", scale_numeric=True)
    X_tr = prep.fit_transform(feats.loc[train_idx])
    X_va = prep.transform(feats.loc[val_idx])

    assert X_tr.shape[1] == X_va.shape[1]
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_va).any()

    # Unseen category in test should be handled cleanly without crashing
    unseen_df = feats.loc[test_idx].copy()
    unseen_df.loc[unseen_df.index[0], "Payment Format"] = "UnseenFormat"
    X_te = prep.transform(unseen_df)
    assert X_te.shape[1] == X_tr.shape[1]


def test_chronological_split_has_zero_temporal_leakage():
    df = _make_sample_df()
    train_idx, val_idx, test_idx = split_chronological(df)

    assert len(train_idx) == 4
    assert len(val_idx) == 4
    assert len(test_idx) == 4

    assert df.loc[train_idx, "day"].max() <= TRAIN_END_DAY
    assert df.loc[val_idx, "day"].min() > TRAIN_END_DAY
    assert df.loc[val_idx, "day"].max() <= VAL_END_DAY
    assert df.loc[test_idx, "day"].min() > VAL_END_DAY

    assert df.loc[train_idx, "epoch_sec"].max() < df.loc[val_idx, "epoch_sec"].min()
    assert df.loc[val_idx, "epoch_sec"].max() < df.loc[test_idx, "epoch_sec"].min()


def test_feature_engineering_no_future_row_leakage():
    df_orig = _make_sample_df()
    df_perturbed = df_orig.copy()
    # Drastically alter future rows (indices 6..11)
    df_perturbed.loc[6:, "Amount Paid"] = 999999.0
    df_perturbed.loc[6:, "Payment Format"] = "Bitcoin"

    feats_orig = engineer_transaction_features(df_orig, include_causal_history=True)
    feats_pert = engineer_transaction_features(df_perturbed, include_causal_history=True)

    # Earlier rows (0..5) must be bit-for-bit identical
    pd.testing.assert_frame_equal(feats_orig.iloc[:6], feats_pert.iloc[:6])


def test_interactive_preprocessor_and_batch_normalization():
    raw_batch = pd.DataFrame(
        [
            {
                "Timestamp": "2019/01/28 14:30",
                "From Bank": "100A",
                "From Account": "ACC1",
                "To Bank": "100A",
                "To Account": "ACC2",
                "Amount Received": 250.0,
                "Receiving Currency": "US Dollar",
                "Amount Paid": 250.0,
                "Payment Currency": "US Dollar",
                "Payment Format": "ACH",
            }
        ]
    )
    norm = normalize_raw_batch_dataframe(raw_batch)
    assert list(norm.columns) == INTERACTIVE_RAW_COLUMNS
    assert int(norm.loc[0, "is_same_bank"]) == 1
    assert int(norm.loc[0, "is_self_account"]) == 0

    prep = build_interactive_preprocessor()
    X_out = prep.fit_transform(norm)
    assert X_out.shape[0] == 1
    assert not np.isnan(X_out).any()
