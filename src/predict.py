"""Inference module for single-transaction and batch CSV predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.explain import explain_interactive_row
from src.features import INTERACTIVE_RAW_COLUMNS, normalize_raw_batch_dataframe


class ModelArtifactMissingError(FileNotFoundError):
    """Raised when trained model artifacts are not available."""


@dataclass(frozen=True)
class PredictionResult:
    probability: float
    predicted_class: int
    risk_tier: str
    threshold_used: float
    contributions: list[dict]


def classify_risk_tier(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.75):
        return "High Risk"
    if probability >= threshold:
        return "Elevated Risk"
    if probability >= threshold * 0.5:
        return "Moderate Risk"
    return "Low Risk"


def load_interactive_model(models_dir: Path = MODELS_DIR) -> tuple[object, dict]:
    """Load the saved interactive pipeline and training metadata."""
    model_path = models_dir / "interactive_xgb_pipeline.joblib"
    meta_path = models_dir / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise ModelArtifactMissingError(
            f"Missing trained model artifacts in {models_dir}. "
            "Run `python -m src.train` to generate model artifacts."
        )
    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text())
    return pipe, meta


def predict_single_transaction(
    transaction: dict,
    models_dir: Path = MODELS_DIR,
) -> PredictionResult:
    """Validate single transaction schema, predict fraud/laundering risk, and explain."""
    pipe, meta = load_interactive_model(models_dir)
    threshold = float(meta["interactive_threshold"])

    row_df = pd.DataFrame([transaction])
    norm_df = normalize_raw_batch_dataframe(row_df)

    prob = float(pipe.predict_proba(norm_df)[0, 1])
    pred_cls = int(prob >= threshold)
    risk = classify_risk_tier(prob, threshold)
    contribs = explain_interactive_row(pipe, norm_df, top_k=8)

    return PredictionResult(
        probability=prob,
        predicted_class=pred_cls,
        risk_tier=risk,
        threshold_used=threshold,
        contributions=contribs,
    )


def predict_batch_dataframe(
    df_input: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Run validated batch predictions on an uploaded CSV DataFrame."""
    pipe, meta = load_interactive_model(models_dir)
    threshold = float(meta["interactive_threshold"])

    norm_df = normalize_raw_batch_dataframe(df_input)
    probs = pipe.predict_proba(norm_df)[:, 1]
    preds = (probs >= threshold).astype(np.int8)
    tiers = [classify_risk_tier(float(p), threshold) for p in probs]

    result_df = df_input.copy()
    result_df["predicted_risk_probability"] = np.round(probs, 6)
    result_df["predicted_is_laundering"] = preds
    result_df["risk_tier"] = tiers
    result_df["decision_threshold"] = round(threshold, 6)
    return result_df
