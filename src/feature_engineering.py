"""Causal feature engineering and sliding windows.

Every feature at minute t uses only data at or before t (trailing windows), so no
information from the future leaks into training or evaluation. Scaling statistics are
fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LABEL_COLS = ("y_fail", "y_prefail", "y_warn", "event_id", "split", "n_samples")


def build_features(
    df: pd.DataFrame,
    analog: list[str],
    digital: list[str],
    windows: list[int],
    stats: list[str],
    diff_sensors: list[str],
) -> pd.DataFrame:
    """Return raw 1-min sensor values plus trailing rolling statistics and first differences."""
    analog = [c for c in analog if c in df.columns]
    digital = [c for c in digital if c in df.columns]
    feats = {c: df[c] for c in analog + digital}

    for w in windows:
        roll = df[analog].rolling(f"{w}min", min_periods=max(2, w // 3))
        for s in stats:
            agg = getattr(roll, s)()
            for c in analog:
                feats[f"{c}_{s}_{w}m"] = agg[c]
    # Duty cycle of digital signals over the longest window (e.g. compressor load fraction)
    wmax = max(windows)
    dig_roll = df[digital].rolling(f"{wmax}min", min_periods=max(2, wmax // 3)).mean()
    for c in digital:
        feats[f"{c}_duty_{wmax}m"] = dig_roll[c]

    # First differences, set to 0 across gaps so a missing hour is not read as a jump
    gap = df.index.to_series().diff() != pd.Timedelta("1min")
    for c in [c for c in diff_sensors if c in df.columns]:
        d = df[c].diff()
        d[gap.values] = 0.0
        feats[f"{c}_diff"] = d

    out = pd.DataFrame(feats, index=df.index)
    # Early rows of each rolling window have std=NaN; fill with 0 (no variation observed yet)
    out = out.fillna(0.0)
    return out.astype("float32")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LABEL_COLS]


class FeatureScaler:
    """StandardScaler that remembers its columns; fit on TRAIN rows only."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame) -> "FeatureScaler":
        self.columns = list(X.columns)
        self.scaler.fit(X.values)
        # Constant columns would divide by ~0; StandardScaler already guards with scale_=1
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(X[self.columns].values).astype("float32")
        return np.clip(Z, -50, 50)  # bound extreme z-scores from sensor glitches


def segment_ids(index: pd.DatetimeIndex, freq: str = "1min") -> np.ndarray:
    """Contiguous-segment id per row; a new segment starts after any gap."""
    gap = index.to_series().diff() != pd.Timedelta(freq)
    return np.cumsum(gap.values)


def make_sequences(
    Z: np.ndarray, index: pd.DatetimeIndex, seq_len: int, stride: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows of length `seq_len` that never cross a data gap.

    Returns (sequences [n, seq_len, f], end_positions [n]) where end_positions are the row
    positions of each window's last minute (the minute the window "scores").
    """
    seg = segment_ids(index)
    ends = np.arange(seq_len - 1, len(Z), stride)
    valid = seg[ends] == seg[ends - seq_len + 1]
    ends = ends[valid]
    if len(ends) == 0:
        return np.empty((0, seq_len, Z.shape[1]), dtype="float32"), ends
    offsets = np.arange(-seq_len + 1, 1)
    seqs = Z[ends[:, None] + offsets[None, :]]
    return seqs.astype("float32"), ends
