"""Leakage-safe Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    BASELINE_CAT_FEATURES,
    BASELINE_NUM_FEATURES,
    ENHANCED_CAT_FEATURES,
    ENHANCED_NUM_FEATURES,
    InteractiveFeatureEngineer,
)


def build_feature_preprocessor(
    feature_set: str = "enhanced",
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation (+ optional scaling) and OHE.

    Fits medians and categories strictly on training data during pipeline.fit().
    """
    if feature_set == "enhanced":
        num_cols = list(ENHANCED_NUM_FEATURES)
        cat_cols = list(ENHANCED_CAT_FEATURES)
    elif feature_set == "baseline":
        num_cols = list(BASELINE_NUM_FEATURES)
        cat_cols = list(BASELINE_CAT_FEATURES)
    else:
        raise ValueError(f"Unsupported feature_set={feature_set!r}")

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype="float32",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_interactive_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """End-to-end preprocessing pipeline starting from raw interactive transaction columns."""
    return Pipeline(
        steps=[
            ("feature_eng", InteractiveFeatureEngineer()),
            (
                "ct",
                build_feature_preprocessor(
                    feature_set="baseline", scale_numeric=scale_numeric
                ),
            ),
        ]
    )
