"""Runtime helpers for cross-platform library loading (e.g., macOS OpenMP for XGBoost)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def ensure_openmp_loaded() -> None:
    """Preload scikit-learn's bundled libomp.dylib on macOS if system libomp is absent."""
    if sys.platform != "darwin":
        return

    try:
        import sklearn  # noqa: F401
    except ImportError:
        return

    sklearn_libomp = Path(sklearn.__file__).resolve().parent / ".dylibs" / "libomp.dylib"
    if sklearn_libomp.exists():
        try:
            ctypes.CDLL(str(sklearn_libomp), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
