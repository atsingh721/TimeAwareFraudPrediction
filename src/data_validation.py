"""Dataset availability and schema validation utilities for the IBM Synthetic AML dataset."""

from __future__ import annotations

import bz2
import csv
from dataclasses import dataclass
from pathlib import Path

from src.config import (
    DATASET_NAME,
    RAW_AML_ARCHIVE,
    RAW_DATA_DIR,
    RAW_HEADER_EXPECTED,
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the required raw transaction dataset file is missing."""


class DatasetSchemaError(ValueError):
    """Raised when the raw dataset header does not match the expected schema."""


@dataclass(frozen=True)
class DatasetFileCheck:
    path: Path
    exists: bool
    size_bytes: int
    header: tuple[str, ...]


def manual_dataset_instructions(raw_dir: Path = RAW_DATA_DIR) -> str:
    """Return clear instructions when the raw dataset archive is missing."""
    return (
        f"Required dataset file for {DATASET_NAME} was not found.\n"
        f"Expected file: {RAW_AML_ARCHIVE}\n\n"
        "Please place trans_3000p2_list.txt.bz2 inside:\n"
        f"  {raw_dir}/\n"
    )


def _read_bz2_header(path: Path) -> tuple[str, ...]:
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
    if not header:
        raise DatasetSchemaError(f"Archive is empty or missing CSV header: {path}")
    return tuple(col.strip() for col in header)


def validate_raw_dataset_file(
    archive_path: Path = RAW_AML_ARCHIVE,
) -> DatasetFileCheck:
    """Verify the raw compressed IBM AML file exists and matches expected columns."""
    if not archive_path.exists():
        raise DatasetNotFoundError(
            f"Missing raw dataset file: {archive_path}\n\n"
            + manual_dataset_instructions(archive_path.parent)
        )

    header = _read_bz2_header(archive_path)
    if list(header) != RAW_HEADER_EXPECTED:
        raise DatasetSchemaError(
            f"Unexpected header in {archive_path.name}.\n"
            f"Expected: {RAW_HEADER_EXPECTED}\n"
            f"Found:    {list(header)}"
        )

    return DatasetFileCheck(
        path=archive_path,
        exists=True,
        size_bytes=archive_path.stat().st_size,
        header=header,
    )


if __name__ == "__main__":
    try:
        info = validate_raw_dataset_file()
        size_mb = info.size_bytes / (1024 * 1024)
        print(
            f"[OK] {info.path.name} ({size_mb:.2f} MB, {len(info.header)} columns)"
        )
    except (DatasetNotFoundError, DatasetSchemaError) as exc:
        print(f"[DATASET CHECK FAILED]\n{exc}")
        raise SystemExit(1)
