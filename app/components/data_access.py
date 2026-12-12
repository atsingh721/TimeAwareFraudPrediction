"""Cached artifact and metric loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import APP_ASSETS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.predict import load_interactive_model


@st.cache_data(show_spinner=False)
def load_json_metric(filename: str) -> dict | None:
    path = METRICS_DIR / filename
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def load_csv_metric(filename: str) -> pd.DataFrame | None:
    path = METRICS_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict | None:
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def load_preview_csv() -> pd.DataFrame | None:
    path = APP_ASSETS_DIR / "dataset_preview.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_batch_template_bytes() -> bytes | None:
    path = APP_ASSETS_DIR / "sample_batch_template.csv"
    if not path.exists():
        return None
    return path.read_bytes()


@st.cache_resource(show_spinner=False)
def get_cached_interactive_model():
    return load_interactive_model(MODELS_DIR)


def get_figure_path(filename: str) -> Path | None:
    path = FIGURES_DIR / filename
    return path if path.exists() else None
