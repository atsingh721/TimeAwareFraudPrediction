"""Streaming ETL for the 45.4M-row IBM Synthetic AML dataset.

Reads trans_3000p2_list.txt.bz2 in chunks, computes exact full-dataset statistics,
partitions and chronologically sorts transactions into daily Parquet files, and
computes strictly causal historical account/bank velocity features across all
45,406,931 transactions before creating the chronological ML modeling sample.
"""

from __future__ import annotations

import json
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    APP_ASSETS_DIR,
    DAILY_PARQUET_DIR,
    DATASET_NAME,
    DATASET_SOURCE_NOTE,
    METRICS_DIR,
    ML_DATASET_PARQUET,
    NA_VALUES,
    RAW_AML_ARCHIVE,
    RAW_COLUMNS,
)
from src.data_validation import validate_raw_dataset_file


def _hex_series_to_int64(series: pd.Series) -> np.ndarray:
    """Convert hex identifier strings deterministically to int64 with CRC fallback."""
    arr = series.astype(str).to_numpy()
    out = np.empty(len(arr), dtype=np.int64)
    for i, val in enumerate(arr):
        try:
            out[i] = int(val, 16) & 0x7FFFFFFFFFFFFFFF
        except ValueError:
            out[i] = zlib.crc32(val.encode("utf-8"))
    return out


def _hex_col_to_int64_fast(series: pd.Series) -> np.ndarray:
    """Fast vectorized-friendly mapping using unique values per chunk."""
    codes, uniques = pd.factorize(series, sort=False)
    mapped_uniques = np.empty(len(uniques), dtype=np.int64)
    for i, val in enumerate(uniques):
        s = str(val)
        try:
            mapped_uniques[i] = int(s, 16) & 0x7FFFFFFFFFFFFFFF
        except ValueError:
            mapped_uniques[i] = zlib.crc32(s.encode("utf-8"))
    return mapped_uniques[codes]


def build_daily_parquets_and_full_stats(
    archive_path: Path = RAW_AML_ARCHIVE,
    daily_dir: Path = DAILY_PARQUET_DIR,
    metrics_dir: Path = METRICS_DIR,
    chunksize: int = 1_000_000,
) -> dict:
    """Stream raw .bz2 archive once into daily sorted Parquet partitions and full metrics."""
    validate_raw_dataset_file(archive_path)
    daily_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = daily_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Clean old parts if re-running
    for old_f in daily_dir.glob("day=*.parquet"):
        old_f.unlink()
    for old_f in parts_dir.glob("*.parquet"):
        old_f.unlink()

    t0 = time.time()
    total_rows = 0
    total_pos = 0
    null_counts = {c: 0 for c in RAW_COLUMNS}
    cross_curr_count = 0
    same_bank_count = 0
    self_acct_count = 0

    daily_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "total_tx": 0,
            "laundering_tx": 0,
            "sum_amt_paid": 0.0,
            "sum_log_amt_paid": 0.0,
            "cross_curr_tx": 0,
            "same_bank_tx": 0,
            "self_acct_tx": 0,
        }
    )
    format_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"total_tx": 0, "laundering_tx": 0, "sum_amt_paid": 0.0}
    )
    currency_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"total_tx": 0, "laundering_tx": 0, "sum_amt_paid": 0.0}
    )
    hourly_stats: dict[int, dict[str, float]] = defaultdict(
        lambda: {"total_tx": 0, "laundering_tx": 0, "sum_amt_paid": 0.0}
    )

    amt_paid_reservoir = []
    rng = np.random.default_rng(42)
    min_ts = None
    max_ts = None

    reader = pd.read_csv(
        archive_path,
        compression="bz2",
        header=0,
        names=RAW_COLUMNS,
        chunksize=chunksize,
        na_values=NA_VALUES,
        dtype={
            "Timestamp": "string",
            "From Bank": "string",
            "From Account": "string",
            "To Bank": "string",
            "To Account": "string",
            "Amount Received": "float64",
            "Receiving Currency": "string",
            "Amount Paid": "float64",
            "Payment Currency": "string",
            "Payment Format": "string",
            "Is Laundering": "Int8",
        },
    )

    part_idx = 0
    for chunk_idx, chunk in enumerate(reader):
        n = len(chunk)
        total_rows += n
        for col in RAW_COLUMNS:
            null_counts[col] += int(chunk[col].isna().sum())

        y = chunk["Is Laundering"].fillna(0).astype(np.int8)
        total_pos += int(y.sum())

        ts_dt = pd.to_datetime(chunk["Timestamp"], format="%Y/%m/%d %H:%M")
        epoch_sec = ((ts_dt - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype(
            np.int64
        )
        day_str = ts_dt.dt.strftime("%Y-%m-%d")
        hour = ts_dt.dt.hour.astype(np.int8)
        dow = ts_dt.dt.dayofweek.astype(np.int8)

        c_min = chunk["Timestamp"].min()
        c_max = chunk["Timestamp"].max()
        min_ts = c_min if min_ts is None or c_min < min_ts else min_ts
        max_ts = c_max if max_ts is None or c_max > max_ts else max_ts

        amt_paid = chunk["Amount Paid"].astype(np.float32)
        amt_rec = chunk["Amount Received"].astype(np.float32)
        amt_paid_filled = amt_paid.fillna(0.0).astype(np.float64)
        log_paid = np.log1p(np.maximum(amt_paid_filled, 0.0))

        is_cross_curr = (chunk["Payment Currency"] != chunk["Receiving Currency"]).astype(np.int8)
        is_same_bank = (chunk["From Bank"] == chunk["To Bank"]).astype(np.int8)
        is_self_acct = (chunk["From Account"] == chunk["To Account"]).astype(np.int8)

        cross_curr_count += int(is_cross_curr.sum())
        same_bank_count += int(is_same_bank.sum())
        self_acct_count += int(is_self_acct.sum())

        # Reservoir/uniform sample of amounts for accurate full-dataset quantiles
        sample_mask = rng.random(n) < 0.01
        amt_paid_reservoir.append(amt_paid[sample_mask].dropna().to_numpy(dtype=np.float64))

        # Aggregate daily stats
        tmp_daily = pd.DataFrame(
            {
                "day": day_str.to_numpy(),
                "y": y.to_numpy(),
                "amt": amt_paid_filled.to_numpy(),
                "log_amt": log_paid,
                "cross": is_cross_curr.to_numpy(),
                "same_b": is_same_bank.to_numpy(),
                "self_a": is_self_acct.to_numpy(),
            }
        )
        for d, grp in tmp_daily.groupby("day"):
            s = daily_stats[str(d)]
            s["total_tx"] += int(len(grp))
            s["laundering_tx"] += int(grp["y"].sum())
            s["sum_amt_paid"] += float(grp["amt"].sum())
            s["sum_log_amt_paid"] += float(grp["log_amt"].sum())
            s["cross_curr_tx"] += int(grp["cross"].sum())
            s["same_bank_tx"] += int(grp["same_b"].sum())
            s["self_acct_tx"] += int(grp["self_a"].sum())

        # Aggregate format stats
        tmp_fmt = pd.DataFrame(
            {"fmt": chunk["Payment Format"].astype(str), "y": y.to_numpy(), "amt": amt_paid_filled}
        )
        for k, grp in tmp_fmt.groupby("fmt"):
            s = format_stats[str(k)]
            s["total_tx"] += int(len(grp))
            s["laundering_tx"] += int(grp["y"].sum())
            s["sum_amt_paid"] += float(grp["amt"].sum())

        # Aggregate currency stats
        tmp_curr = pd.DataFrame(
            {"curr": chunk["Payment Currency"].astype(str), "y": y.to_numpy(), "amt": amt_paid_filled}
        )
        for k, grp in tmp_curr.groupby("curr"):
            s = currency_stats[str(k)]
            s["total_tx"] += int(len(grp))
            s["laundering_tx"] += int(grp["y"].sum())
            s["sum_amt_paid"] += float(grp["amt"].sum())

        # Aggregate hourly stats
        tmp_hr = pd.DataFrame(
            {"hr": hour.to_numpy(), "y": y.to_numpy(), "amt": amt_paid_filled}
        )
        for k, grp in tmp_hr.groupby("hr"):
            s = hourly_stats[int(k)]
            s["total_tx"] += int(len(grp))
            s["laundering_tx"] += int(grp["y"].sum())
            s["sum_amt_paid"] += float(grp["amt"].sum())

        # Compact Parquet representation
        out_df = pd.DataFrame(
            {
                "epoch_sec": epoch_sec.to_numpy(),
                "day": day_str.to_numpy(),
                "hour": hour.to_numpy(),
                "day_of_week": dow.to_numpy(),
                "from_bank_id": _hex_col_to_int64_fast(chunk["From Bank"]),
                "from_acct_id": _hex_col_to_int64_fast(chunk["From Account"]),
                "to_bank_id": _hex_col_to_int64_fast(chunk["To Bank"]),
                "to_acct_id": _hex_col_to_int64_fast(chunk["To Account"]),
                "Amount Received": amt_rec.to_numpy(),
                "Receiving Currency": chunk["Receiving Currency"].astype("category"),
                "Amount Paid": amt_paid.to_numpy(),
                "Payment Currency": chunk["Payment Currency"].astype("category"),
                "Payment Format": chunk["Payment Format"].astype("category"),
                "is_cross_currency": is_cross_curr.to_numpy(),
                "is_same_bank": is_same_bank.to_numpy(),
                "is_self_account": is_self_acct.to_numpy(),
                "Is Laundering": y.to_numpy(),
            }
        )

        for d, grp in out_df.groupby("day", sort=False):
            part_file = parts_dir / f"day={d}_part={part_idx:05d}.parquet"
            grp.drop(columns=["day"]).to_parquet(part_file, index=False, compression="snappy")
            part_idx += 1

        if (chunk_idx + 1) % 10 == 0:
            print(f"[ETL Pass 1] Streamed {total_rows:,} rows in {time.time() - t0:.1f}s...")

    # Consolidate and chronologically sort each daily Parquet
    print("[ETL Pass 1] Consolidating and sorting daily Parquet partitions...")
    days = sorted(daily_stats.keys())
    dup_count_total = 0
    for d in days:
        part_files = sorted(parts_dir.glob(f"day={d}_part=*.parquet"))
        day_df = pd.concat([pd.read_parquet(p) for p in part_files], ignore_index=True)
        day_df = day_df.sort_values("epoch_sec", kind="mergesort").reset_index(drop=True)
        dup_count_total += int(day_df.duplicated().sum())
        day_df.to_parquet(daily_dir / f"day={d}.parquet", index=False, compression="snappy")
        for p in part_files:
            p.unlink()
    parts_dir.rmdir()

    # Save exact full-dataset metrics
    all_amt_sample = np.concatenate(amt_paid_reservoir)
    quantiles = {
        "min": float(np.min(all_amt_sample)),
        "p05": float(np.quantile(all_amt_sample, 0.05)),
        "p25": float(np.quantile(all_amt_sample, 0.25)),
        "p50": float(np.quantile(all_amt_sample, 0.50)),
        "p75": float(np.quantile(all_amt_sample, 0.75)),
        "p90": float(np.quantile(all_amt_sample, 0.90)),
        "p95": float(np.quantile(all_amt_sample, 0.95)),
        "p99": float(np.quantile(all_amt_sample, 0.99)),
        "max": float(np.max(all_amt_sample)),
        "mean": float(np.mean(all_amt_sample)),
    }
    (metrics_dir / "amount_quantiles.json").write_text(json.dumps(quantiles, indent=2))

    daily_rows = []
    for d in days:
        s = daily_stats[d]
        tot = s["total_tx"]
        pos = s["laundering_tx"]
        daily_rows.append(
            {
                "day": d,
                "total_tx": tot,
                "genuine_tx": tot - pos,
                "laundering_tx": pos,
                "laundering_rate_pct": (pos / tot) * 100.0 if tot else 0.0,
                "mean_amt_paid": s["sum_amt_paid"] / tot if tot else 0.0,
                "mean_log_amt_paid": s["sum_log_amt_paid"] / tot if tot else 0.0,
                "cross_currency_pct": (s["cross_curr_tx"] / tot) * 100.0 if tot else 0.0,
                "same_bank_pct": (s["same_bank_tx"] / tot) * 100.0 if tot else 0.0,
                "self_account_pct": (s["self_acct_tx"] / tot) * 100.0 if tot else 0.0,
            }
        )
    pd.DataFrame(daily_rows).to_csv(metrics_dir / "daily_summary.csv", index=False)

    fmt_rows = []
    for k, s in sorted(format_stats.items()):
        tot = s["total_tx"]
        pos = s["laundering_tx"]
        fmt_rows.append(
            {
                "payment_format": k,
                "total_tx": tot,
                "laundering_tx": pos,
                "laundering_rate_pct": (pos / tot) * 100.0 if tot else 0.0,
                "share_pct": (tot / total_rows) * 100.0,
                "mean_amt_paid": s["sum_amt_paid"] / tot if tot else 0.0,
            }
        )
    pd.DataFrame(fmt_rows).to_csv(metrics_dir / "format_summary.csv", index=False)

    curr_rows = []
    for k, s in sorted(currency_stats.items()):
        tot = s["total_tx"]
        pos = s["laundering_tx"]
        curr_rows.append(
            {
                "payment_currency": k,
                "total_tx": tot,
                "laundering_tx": pos,
                "laundering_rate_pct": (pos / tot) * 100.0 if tot else 0.0,
                "share_pct": (tot / total_rows) * 100.0,
                "mean_amt_paid": s["sum_amt_paid"] / tot if tot else 0.0,
            }
        )
    pd.DataFrame(curr_rows).to_csv(metrics_dir / "currency_summary.csv", index=False)

    hr_rows = []
    for k in sorted(hourly_stats.keys()):
        s = hourly_stats[k]
        tot = s["total_tx"]
        pos = s["laundering_tx"]
        hr_rows.append(
            {
                "hour": k,
                "total_tx": tot,
                "laundering_tx": pos,
                "laundering_rate_pct": (pos / tot) * 100.0 if tot else 0.0,
                "mean_amt_paid": s["sum_amt_paid"] / tot if tot else 0.0,
            }
        )
    pd.DataFrame(hr_rows).to_csv(metrics_dir / "hourly_summary.csv", index=False)

    missing_rows = [
        {
            "column": col,
            "missing_count": cnt,
            "missing_pct": (cnt / total_rows) * 100.0,
        }
        for col, cnt in null_counts.items()
    ]
    pd.DataFrame(missing_rows).to_csv(metrics_dir / "missing_summary.csv", index=False)

    summary = {
        "dataset_name": DATASET_NAME,
        "dataset_source_note": DATASET_SOURCE_NOTE,
        "total_transactions": total_rows,
        "genuine_transactions": total_rows - total_pos,
        "laundering_transactions": total_pos,
        "laundering_rate_pct": (total_pos / total_rows) * 100.0,
        "timestamp_min": min_ts,
        "timestamp_max": max_ts,
        "num_days": len(days),
        "duplicate_rows_detected": dup_count_total,
        "cross_currency_pct": (cross_curr_count / total_rows) * 100.0,
        "same_bank_pct": (same_bank_count / total_rows) * 100.0,
        "self_account_pct": (self_acct_count / total_rows) * 100.0,
        "missing_counts": null_counts,
        "etl_seconds": round(time.time() - t0, 2),
    }
    (metrics_dir / "full_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[ETL Pass 1] Completed in {summary['etl_seconds']}s.")
    return summary


def build_causal_ml_sample(
    daily_dir: Path = DAILY_PARQUET_DIR,
    output_parquet: Path = ML_DATASET_PARQUET,
    sample_stride: int = 10,
) -> Path:
    """Compute strictly causal historical features across all 45.4M sorted transactions
    day-by-day, and extract a deterministic 1-in-N chronological sample for modeling.
    """
    t0 = time.time()
    daily_files = sorted(daily_dir.glob("day=*.parquet"))
    if not daily_files:
        raise FileNotFoundError(f"No daily parquet files found in {daily_dir}")

    # Running causal state across days (updated strictly AFTER each day is processed)
    from_acct_cnt: dict[int, int] = {}
    from_acct_sum: dict[int, float] = {}
    from_acct_last_ts: dict[int, int] = {}
    to_acct_cnt: dict[int, int] = {}
    to_acct_sum: dict[int, float] = {}
    from_bank_cnt: dict[int, int] = {}
    to_bank_cnt: dict[int, int] = {}

    sample_frames = []
    global_offset = 0

    for df_path in daily_files:
        day_label = df_path.stem.replace("day=", "")
        df = pd.read_parquet(df_path)
        n = len(df)

        amt_paid_fill = df["Amount Paid"].fillna(0.0).astype(np.float64)
        amt_rec_fill = df["Amount Received"].fillna(0.0).astype(np.float64)

        df["_ap_fill"] = amt_paid_fill
        df["_ar_fill"] = amt_rec_fill

        # Within-day strictly prior counts and sums (0 for first tx of the day)
        g_fa = df.groupby("from_acct_id", sort=False)
        in_day_fa_cnt = g_fa.cumcount().to_numpy(dtype=np.int32)
        in_day_fa_sum = (
            g_fa["_ap_fill"].cumsum().to_numpy(dtype=np.float64) - amt_paid_fill.to_numpy()
        )
        in_day_fa_prev_ts = g_fa["epoch_sec"].shift(1).to_numpy(dtype=np.float64)

        g_ta = df.groupby("to_acct_id", sort=False)
        in_day_ta_cnt = g_ta.cumcount().to_numpy(dtype=np.int32)
        in_day_ta_sum = (
            g_ta["_ar_fill"].cumsum().to_numpy(dtype=np.float64) - amt_rec_fill.to_numpy()
        )

        in_day_fb_cnt = df.groupby("from_bank_id", sort=False).cumcount().to_numpy(dtype=np.int32)
        in_day_tb_cnt = df.groupby("to_bank_id", sort=False).cumcount().to_numpy(dtype=np.int32)

        # Add prior-day causal carry-over via vectorized series mapping
        fa_ids = df["from_acct_id"]
        ta_ids = df["to_acct_id"]
        fb_ids = df["from_bank_id"]
        tb_ids = df["to_bank_id"]

        prior_fa_cnt = in_day_fa_cnt + fa_ids.map(from_acct_cnt).fillna(0).to_numpy(dtype=np.int32)
        prior_fa_sum = in_day_fa_sum + fa_ids.map(from_acct_sum).fillna(0.0).to_numpy(dtype=np.float64)
        carry_last_ts = fa_ids.map(from_acct_last_ts).to_numpy(dtype=np.float64)
        prev_ts = np.where(np.isnan(in_day_fa_prev_ts), carry_last_ts, in_day_fa_prev_ts)
        secs_since_last = np.where(
            np.isnan(prev_ts), -1.0, df["epoch_sec"].to_numpy(dtype=np.float64) - prev_ts
        )

        prior_ta_cnt = in_day_ta_cnt + ta_ids.map(to_acct_cnt).fillna(0).to_numpy(dtype=np.int32)
        prior_ta_sum = in_day_ta_sum + ta_ids.map(to_acct_sum).fillna(0.0).to_numpy(dtype=np.float64)

        prior_fb_cnt = in_day_fb_cnt + fb_ids.map(from_bank_cnt).fillna(0).to_numpy(dtype=np.int32)
        prior_tb_cnt = in_day_tb_cnt + tb_ids.map(to_bank_cnt).fillna(0).to_numpy(dtype=np.int32)

        # Prior mean (NaN when zero prior transactions, imputed later inside training pipeline)
        prior_fa_avg = np.where(prior_fa_cnt > 0, prior_fa_sum / np.maximum(prior_fa_cnt, 1), np.nan)
        prior_ta_avg = np.where(prior_ta_cnt > 0, prior_ta_sum / np.maximum(prior_ta_cnt, 1), np.nan)

        # Deterministic systematic 1-in-N chronological sample
        keep_mask = ((np.arange(n) + global_offset) % sample_stride) == 0
        global_offset = (global_offset + n) % sample_stride

        sub = df.loc[keep_mask].drop(columns=["_ap_fill", "_ar_fill"]).copy()
        sub["day"] = day_label
        sub["from_acct_prior_tx_count"] = prior_fa_cnt[keep_mask]
        sub["from_acct_prior_avg_amt"] = prior_fa_avg[keep_mask].astype(np.float32)
        sub["from_acct_secs_since_last_tx"] = secs_since_last[keep_mask].astype(np.float32)
        sub["to_acct_prior_tx_count"] = prior_ta_cnt[keep_mask]
        sub["to_acct_prior_avg_amt"] = prior_ta_avg[keep_mask].astype(np.float32)
        sub["from_bank_prior_tx_count"] = prior_fb_cnt[keep_mask]
        sub["to_bank_prior_tx_count"] = prior_tb_cnt[keep_mask]
        sample_frames.append(sub)

        # Update cross-day causal carry-over dictionaries AFTER day is processed
        fa_agg = pd.DataFrame(
            {"id": fa_ids, "amt": amt_paid_fill, "ts": df["epoch_sec"]}
        ).groupby("id", sort=False).agg(cnt=("amt", "size"), amt=("amt", "sum"), last_ts=("ts", "max"))
        for k, cnt_v, amt_v, ts_v in zip(
            fa_agg.index.to_numpy(),
            fa_agg["cnt"].to_numpy(),
            fa_agg["amt"].to_numpy(),
            fa_agg["ts" if "ts" in fa_agg else "last_ts"].to_numpy(),
        ):
            ki = int(k)
            from_acct_cnt[ki] = from_acct_cnt.get(ki, 0) + int(cnt_v)
            from_acct_sum[ki] = from_acct_sum.get(ki, 0.0) + float(amt_v)
            from_acct_last_ts[ki] = int(ts_v)

        ta_agg = pd.DataFrame({"id": ta_ids, "amt": amt_rec_fill}).groupby("id", sort=False).agg(
            cnt=("amt", "size"), amt=("amt", "sum")
        )
        for k, cnt_v, amt_v in zip(
            ta_agg.index.to_numpy(), ta_agg["cnt"].to_numpy(), ta_agg["amt"].to_numpy()
        ):
            ki = int(k)
            to_acct_cnt[ki] = to_acct_cnt.get(ki, 0) + int(cnt_v)
            to_acct_sum[ki] = to_acct_sum.get(ki, 0.0) + float(amt_v)

        fb_vc = fb_ids.value_counts()
        for k, cnt_v in zip(fb_vc.index.to_numpy(), fb_vc.to_numpy()):
            ki = int(k)
            from_bank_cnt[ki] = from_bank_cnt.get(ki, 0) + int(cnt_v)

        tb_vc = tb_ids.value_counts()
        for k, cnt_v in zip(tb_vc.index.to_numpy(), tb_vc.to_numpy()):
            ki = int(k)
            to_bank_cnt[ki] = to_bank_cnt.get(ki, 0) + int(cnt_v)

        print(f"[ETL Pass 2] Day {day_label}: {n:,} rows processed ({len(sub):,} sampled)")

    sample_df = pd.concat(sample_frames, ignore_index=True)
    # Enforce category dtypes consistently across days
    for cat_col in ("Receiving Currency", "Payment Currency", "Payment Format", "day"):
        sample_df[cat_col] = sample_df[cat_col].astype("category")

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_parquet(output_parquet, index=False, compression="snappy")
    print(
        f"[ETL Pass 2] Wrote {len(sample_df):,} rows "
        f"({int(sample_df['Is Laundering'].sum()):,} positives) "
        f"to {output_parquet} in {time.time() - t0:.1f}s."
    )
    return output_parquet


def export_app_sample_assets(
    archive_path: Path = RAW_AML_ARCHIVE,
    assets_dir: Path = APP_ASSETS_DIR,
) -> None:
    """Export small preview and batch-prediction CSV templates from real dataset rows."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(
        archive_path,
        compression="bz2",
        header=0,
        names=RAW_COLUMNS,
        nrows=5000,
        na_values=NA_VALUES,
    )
    # Save 100-row dataset preview (for Page 2 preview table)
    df.head(100).to_csv(assets_dir / "dataset_preview.csv", index=False)

    # Save 20-row batch prediction template (without target column)
    template_cols = [
        "Timestamp",
        "From Bank",
        "From Account",
        "To Bank",
        "To Account",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
    ]
    df[template_cols].head(20).to_csv(assets_dir / "sample_batch_template.csv", index=False)


if __name__ == "__main__":
    summary = build_daily_parquets_and_full_stats()
    print("Full dataset summary:", json.dumps(summary, indent=2))
    build_causal_ml_sample()
    export_app_sample_assets()
