"""Data ingestion and preprocessing for MetroPT-3.

Responsibilities
----------------
* Download the dataset (when the network allows) or explain how to place it manually.
* Inspect the raw file (size, columns, missing values, duplicates, sampling rate, gaps).
* Clean: parse timestamps, drop duplicates, sort chronologically, resample to 1-min bins.
* Attach failure labels from the *published* maintenance reports (the CSV is unlabeled).
* Chronological train / validation / test split (never random).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("sonder.data")

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"

MANUAL_INSTRUCTIONS = """
MetroPT-3 could not be downloaded automatically.
  1. Open https://archive.ics.uci.edu/dataset/791/metropt+3 and click "Download" (~208 MB).
  2. Unzip it and copy  MetroPT3(AirCompressor).csv  into  Sonder_Submission/data/raw/
  3. Re-run:  python train.py
"""


# --------------------------------------------------------------------------- ingestion
def ensure_dataset(raw_csv: str | Path, timeout: int = 60) -> Path:
    """Return the path to the raw CSV, downloading it if it is not already present.

    Raises FileNotFoundError with manual-upload instructions when download is impossible.
    """
    raw_csv = Path(raw_csv)
    if raw_csv.exists():
        return raw_csv
    # Accept any CSV whose name starts with MetroPT3 in the raw folder (manual uploads vary).
    candidates = sorted(raw_csv.parent.glob("MetroPT3*.csv")) if raw_csv.parent.exists() else []
    if candidates:
        return candidates[0]
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    log.info("Raw CSV not found, attempting download from UCI ...")
    try:
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=timeout) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            with zf.open(name) as src, open(raw_csv, "wb") as dst:
                dst.write(src.read())
        log.info("Downloaded %s", raw_csv)
        return raw_csv
    except Exception as exc:  # network blocked, URL moved, etc.
        raise FileNotFoundError(f"Download failed ({exc}).\n{MANUAL_INSTRUCTIONS}") from exc


def load_raw(path: str | Path, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Read the raw CSV, drop the exported pandas index column, parse timestamps."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    drop = [c for c in df.columns if c.lower().startswith("unnamed") or c == ""]
    df = df.drop(columns=drop)
    if timestamp_col not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_col}' not found. Columns: {list(df.columns)}")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    return df


# --------------------------------------------------------------------------- inspection
def inspect_raw(df: pd.DataFrame, timestamp_col: str = "timestamp") -> dict:
    """Summarise the raw data so the report documents what was actually received."""
    ts = df[timestamp_col]
    ts_sorted = ts.dropna().sort_values()
    deltas = ts_sorted.diff().dt.total_seconds().dropna()
    numeric = df.select_dtypes(include=[np.number])
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "unparseable_timestamps": int(ts.isna().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_timestamps": int(ts.duplicated().sum()),
        "is_sorted": bool(ts.dropna().is_monotonic_increasing),
        "start": str(ts_sorted.iloc[0]) if len(ts_sorted) else None,
        "end": str(ts_sorted.iloc[-1]) if len(ts_sorted) else None,
        "median_sampling_seconds": float(deltas.median()) if len(deltas) else None,
        "gaps_over_5min": int((deltas > 300).sum()),
        "gaps_over_1h": int((deltas > 3600).sum()),
        "longest_gap_hours": float(deltas.max() / 3600) if len(deltas) else None,
        "describe": numeric.describe().T.round(4).to_dict(orient="index"),
    }


# --------------------------------------------------------------------------- cleaning
def clean_and_resample(
    df: pd.DataFrame,
    analog: list[str],
    digital: list[str],
    timestamp_col: str = "timestamp",
    rule: str = "1min",
    max_ffill: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Deduplicate, sort, and aggregate to fixed bins.

    Analog sensors -> bin mean. Digital sensors -> bin mean (= fraction of time active,
    a duty cycle in [0, 1]). Short gaps (<= max_ffill bins) are forward-filled; longer
    gaps are left out entirely rather than invented.
    """
    stats: dict = {"rows_in": int(len(df))}
    df = df.dropna(subset=[timestamp_col])
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=[timestamp_col], keep="first")
    df = df.sort_values(timestamp_col)
    stats["rows_after_dedup"] = int(len(df))

    cols = [c for c in analog + digital if c in df.columns]
    missing_cols = [c for c in analog + digital if c not in df.columns]
    if missing_cols:
        log.warning("Configured sensors missing from file and skipped: %s", missing_cols)
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")

    g = df.set_index(timestamp_col)[cols].resample(rule)
    out = g.mean()
    out["n_samples"] = g.size()
    stats["bins_total"] = int(len(out))
    stats["bins_empty"] = int((out["n_samples"] == 0).sum())

    out[cols] = out[cols].ffill(limit=max_ffill)
    keep = out[cols].notna().all(axis=1)
    out = out[keep]
    stats["bins_kept"] = int(len(out))
    stats["bins_dropped_long_gaps"] = int((~keep).sum())
    out.index.name = "timestamp"
    return out, stats


# --------------------------------------------------------------------------- labels
def failure_table(cfg: dict) -> pd.DataFrame:
    rows = []
    for f in cfg["failures"]:
        rows.append({**f, "start": pd.Timestamp(f["start"]), "end": pd.Timestamp(f["end"])})
    return pd.DataFrame(rows)


def add_labels(df: pd.DataFrame, failures: pd.DataFrame, horizon_hours: float) -> pd.DataFrame:
    """Attach labels derived only from the published failure reports.

    y_fail    1 inside a reported failure interval.
    y_prefail 1 during the strictly pre-failure warning horizon only.
    y_warn    1 from `horizon_hours` before a failure start until its end (combined
              warning/detection target retained for continuity with earlier runs).
    event_id  id of the failure the minute belongs to (warning or failure window), else 0.
    """
    df = df.copy()
    idx = df.index
    df["y_fail"] = 0
    df["y_prefail"] = 0
    df["y_warn"] = 0
    df["event_id"] = 0
    h = pd.Timedelta(hours=horizon_hours)
    for _, f in failures.iterrows():
        in_fail = (idx >= f["start"]) & (idx <= f["end"])
        in_prefail = (idx >= f["start"] - h) & (idx < f["start"])
        in_warn = in_prefail | in_fail
        df.loc[in_fail, "y_fail"] = 1
        df.loc[in_prefail, "y_prefail"] = 1
        df.loc[in_warn, "y_warn"] = 1
        df.loc[in_warn, "event_id"] = int(f["id"])
    return df


# --------------------------------------------------------------------------- split
def chronological_split(df: pd.DataFrame, train_end: str, val_end: str) -> pd.Series:
    """Return a Series with values train / val / test assigned purely by time."""
    t1, t2 = pd.Timestamp(train_end), pd.Timestamp(val_end)
    split = pd.Series("test", index=df.index)
    split[df.index < t2] = "val"
    split[df.index < t1] = "train"
    return split
