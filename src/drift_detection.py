"""Concept-drift monitoring with River's ADWIN and Page-Hinkley detectors, plus a
Kolmogorov-Smirnov distribution comparison used for visual diagnostics.

What is monitored
-----------------
1. Sensor distributions: hourly means of key sensors, standardised with TRAIN statistics.
2. Model behaviour: hourly mean anomaly score of the deployed detector (an unsupervised
   proxy for model error, since true labels arrive late or never).

A drift alarm means "the data no longer looks like what the model was trained on".
It does NOT mean equipment failure; that distinction is kept throughout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from river.drift import ADWIN, PageHinkley
from scipy.stats import ks_2samp


def make_detectors(cfg: dict) -> dict:
    d = cfg["drift"]
    return {
        "ADWIN": lambda: ADWIN(delta=d["adwin"]["delta"]),
        "PageHinkley": lambda: PageHinkley(mode="both", **d["page_hinkley"]),
    }


def hourly_signals(df: pd.DataFrame, cols: list[str], ref_mask: np.ndarray) -> pd.DataFrame:
    """Hourly means, z-scored with statistics from the reference (training) rows."""
    ref = df.loc[ref_mask, cols]
    mu, sd = ref.mean(), ref.std().replace(0, 1.0)
    z = (df[cols] - mu) / sd
    return z.resample("1h").mean().dropna(how="all")


def run_detectors(signals: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Feed each signal through fresh ADWIN and Page-Hinkley instances.

    Returns one row per detection: timestamp, detector, signal, value.
    """
    factories = make_detectors(cfg)
    events = []
    for col in signals.columns:
        s = signals[col].dropna()
        for dname, make in factories.items():
            det = make()
            for ts, v in s.items():
                det.update(float(v))
                if det.drift_detected:
                    events.append({"timestamp": ts, "detector": dname, "signal": col, "value": float(v)})
    return pd.DataFrame(events, columns=["timestamp", "detector", "signal", "value"])


class StreamingDriftMonitor:
    """Incremental version used inside the adaptive-learning loop.

    Call `update(hour_ts, values_dict)` once per hour; returns the list of (detector, signal)
    pairs that fired. `reset()` re-arms all detectors after the model is retrained, so
    drift is measured relative to the new model's reference.
    """

    def __init__(self, cfg: dict, signals: list[str]):
        self.cfg, self.signals = cfg, list(signals)
        self.factories = make_detectors(cfg)
        self.reset()

    def reset(self) -> None:
        self.dets = {(d, s): f() for s in self.signals for d, f in self.factories.items()}

    def update(self, values: dict) -> list[tuple[str, str]]:
        fired = []
        for (d, s), det in self.dets.items():
            v = values.get(s)
            if v is None or not np.isfinite(v):
                continue
            det.update(float(v))
            if det.drift_detected:
                fired.append((d, s))
        return fired


def ks_drift_table(df: pd.DataFrame, cols: list[str], ref_days: int, win_days: int,
                   start: pd.Timestamp | None = None) -> pd.DataFrame:
    """KS statistic of each non-overlapping `win_days` window vs. the first `ref_days`."""
    start = start or df.index[0]
    ref = df.loc[start:start + pd.Timedelta(days=ref_days)]
    rows = []
    t = start + pd.Timedelta(days=ref_days)
    while t < df.index[-1]:
        w = df.loc[t:t + pd.Timedelta(days=win_days)]
        if len(w) > 100:
            for c in cols:
                ks = ks_2samp(ref[c].values, w[c].values)
                rows.append({"window_start": t, "sensor": c, "ks_stat": ks.statistic, "p_value": ks.pvalue})
        t += pd.Timedelta(days=win_days)
    return pd.DataFrame(rows)
