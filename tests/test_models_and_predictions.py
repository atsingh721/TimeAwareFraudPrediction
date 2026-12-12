"""Tests for drift metrics, evaluation metrics, model loading, predictions, and dashboard syntax."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, PROJECT_ROOT
from src.drift import calculate_categorical_drift, calculate_numeric_psi, classify_psi_status
from src.evaluate import compute_classification_metrics, select_optimal_threshold
from src.predict import (
    ModelArtifactMissingError,
    load_interactive_model,
    predict_batch_dataframe,
    predict_single_transaction,
)


def test_psi_and_drift_detection_behavior():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=5000)
    same = rng.normal(loc=0.0, scale=1.0, size=5000)
    shifted = rng.normal(loc=2.5, scale=1.2, size=5000)

    psi_same = calculate_numeric_psi(ref, same)
    psi_shifted = calculate_numeric_psi(ref, shifted)

    assert psi_same < 0.05
    assert classify_psi_status(psi_same) == "Stable"
    assert psi_shifted >= 0.25
    assert classify_psi_status(psi_shifted) == "Significant Drift"

    cat_ref = pd.Series(["ACH"] * 500 + ["Credit Card"] * 500)
    cat_shift = pd.Series(["ACH"] * 50 + ["Credit Card"] * 950)
    cat_res = calculate_categorical_drift(cat_ref, cat_shift)
    assert cat_res["psi"] >= 0.25
    assert cat_res["p_value"] < 0.01


def test_evaluation_metrics_and_threshold_selection():
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    y_prob = np.array([0.05, 0.1, 0.2, 0.15, 0.9, 0.85, 0.3, 0.7, 0.25, 0.1])

    thr = select_optimal_threshold(y_true, y_prob)
    assert 0.3 <= thr <= 0.85

    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["fpr"] == 0.0
    assert m["fnr"] == 0.0


def test_missing_model_artifacts_raises_clear_error(tmp_path: Path):
    with pytest.raises(ModelArtifactMissingError):
        load_interactive_model(tmp_path)


def test_saved_model_single_and_batch_predictions():
    model_file = MODELS_DIR / "interactive_xgb_pipeline.joblib"
    if not model_file.exists():
        pytest.skip("Trained model artifact not present yet; run training before this test.")

    sample_tx = {
        "Amount Paid": 1250.0,
        "Amount Received": 1250.0,
        "Payment Currency": "US Dollar",
        "Receiving Currency": "US Dollar",
        "Payment Format": "ACH",
        "hour": 14,
        "day_of_week": 2,
        "is_same_bank": 0,
        "is_self_account": 0,
    }
    res = predict_single_transaction(sample_tx, MODELS_DIR)
    assert 0.0 <= res.probability <= 1.0
    assert res.predicted_class in (0, 1)
    assert len(res.contributions) > 0

    batch_df = pd.DataFrame([sample_tx, {**sample_tx, "Payment Format": "Reinvestment"}])
    out_df = predict_batch_dataframe(batch_df, MODELS_DIR)
    assert len(out_df) == 2
    assert "predicted_risk_probability" in out_df.columns
    assert "predicted_is_laundering" in out_df.columns
    assert "risk_tier" in out_df.columns


def test_streamlit_app_files_compile_cleanly():
    app_dir = PROJECT_ROOT / "app"
    py_files = list(app_dir.rglob("*.py"))
    assert len(py_files) >= 1
    for f in py_files:
        py_compile.compile(str(f), doraise=True)


def test_streamlit_pages_run_without_exception():
    from streamlit.testing.v1 import AppTest

    if not (MODELS_DIR / "model_metadata.json").exists():
        pytest.skip("Model metadata not present yet.")

    app_files = [PROJECT_ROOT / "app" / "app.py"] + sorted(
        (PROJECT_ROOT / "app" / "pages").glob("*.py")
    )
    for app_file in app_files:
        at = AppTest.from_file(str(app_file), default_timeout=20)
        at.run()
        assert not at.exception, f"Exception in {app_file.name}: {at.exception}"
