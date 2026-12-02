"""Evaluation: point-wise, event-wise, temporal and computational metrics.

Point-wise metrics treat every minute as a sample with target y_warn. Because only four
failure events exist, event-wise metrics (was each failure warned about, how early, how
many false alarm episodes per day) are the more meaningful summary and are reported
alongside, never replaced by, the point-wise numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def pointwise_metrics(y: np.ndarray, alarm: np.ndarray, score: np.ndarray | None = None) -> dict:
    y = np.asarray(y).astype(int)
    alarm = np.asarray(alarm).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, alarm, labels=[0, 1]).ravel()
    out = {
        "precision": precision_score(y, alarm, zero_division=0),
        "recall": recall_score(y, alarm, zero_division=0),
        "f1": f1_score(y, alarm, zero_division=0),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "n": int(len(y)), "positives": int(y.sum()),
    }
    if score is not None:
        s = np.asarray(score, dtype=float)
        ok = np.isfinite(s)
        if ok.any() and 0 < y[ok].sum() < ok.sum():
            out["roc_auc"] = roc_auc_score(y[ok], s[ok])
            out["pr_auc"] = average_precision_score(y[ok], s[ok])
        else:
            out["roc_auc"] = out["pr_auc"] = float("nan")
    return out


def classification_metrics(y: np.ndarray, alarm: np.ndarray, score: np.ndarray | None = None) -> dict:
    """Point metrics with accuracy and specificity for report tables.

    ``pointwise_metrics`` is retained as the compact historical interface.  This
    wrapper makes the complete metric definition explicit without silently
    changing old result files.
    """
    out = pointwise_metrics(y, alarm, score)
    out["accuracy"] = (out["tp"] + out["tn"]) / max(out["n"], 1)
    out["specificity"] = out["tn"] / max(out["tn"] + out["fp"], 1)
    out["false_negative_rate"] = out["fn"] / max(out["fn"] + out["tp"], 1)
    return out


def alarm_episodes(index: pd.DatetimeIndex, alarm: np.ndarray, merge_gap_min: int = 30) -> pd.DataFrame:
    """Group alarm minutes into episodes (runs separated by > merge_gap_min minutes)."""
    t = index[np.asarray(alarm).astype(bool)]
    if len(t) == 0:
        return pd.DataFrame(columns=["start", "end", "minutes"])
    new = np.r_[True, np.diff(t.values) > np.timedelta64(merge_gap_min, "m")]
    gid = np.cumsum(new)
    df = pd.DataFrame({"t": t, "g": gid})
    ep = df.groupby("g")["t"].agg(["min", "max", "count"]).rename(
        columns={"min": "start", "max": "end", "count": "minutes"})
    return ep.reset_index(drop=True)


def event_metrics(index: pd.DatetimeIndex, alarm: np.ndarray, failures: pd.DataFrame,
                  horizon_hours: float) -> tuple[pd.DataFrame, dict]:
    """Evaluate warnings and in-failure detections separately.

    A warning is successful only if an *alarm episode begins* in the strictly
    pre-failure interval ``[start-horizon, start)``.  An alarm that begins after
    onset is a detection, not an early prediction.  This avoids giving credit to
    an old, persistent alarm simply because it happens to overlap a warning
    window.  The legacy ``detected``/``event_recall`` fields remain aliases for
    combined warning-or-detection outcomes so old consumers remain readable.
    """
    h = pd.Timedelta(hours=horizon_hours)
    alarm = np.asarray(alarm).astype(bool)
    eps = alarm_episodes(index, alarm)
    rows = []
    covered = np.zeros(len(index), dtype=bool)
    for _, f in failures.iterrows():
        window = (index >= f["start"] - h) & (index <= f["end"])
        pre = (index >= f["start"] - h) & (index < f["start"])
        active = (index >= f["start"]) & (index <= f["end"])
        covered |= window
        if not window.any():
            continue  # failure outside the evaluated period
        valid_eps = eps[(eps["start"] >= f["start"] - h) & (eps["start"] <= f["end"])]
        early = valid_eps[(valid_eps["start"] >= f["start"] - h) & (valid_eps["start"] < f["start"])]
        detected = valid_eps[(valid_eps["start"] >= f["start"]) & (valid_eps["start"] <= f["end"])]
        first_early = early["start"].iloc[0] if len(early) else pd.NaT
        first_detection = detected["start"].iloc[0] if len(detected) else pd.NaT
        early_warned, failure_detected = bool(len(early)), bool(len(detected))
        combined = early_warned or failure_detected
        first = first_early if early_warned else first_detection
        lead = ((f["start"] - first_early).total_seconds() / 60) if early_warned else np.nan
        delay = ((first_detection - f["start"]).total_seconds() / 60) if failure_detected else np.nan
        rows.append({"failure_id": int(f["id"]), "early_warned": early_warned,
                     "failure_detected": failure_detected, "combined_detected": combined,
                     "first_early_alarm": first_early, "first_detection_alarm": first_detection,
                     "first_alarm": first, "lead_time_min": lead, "delay_min": delay,
                     "detected": combined,  # legacy alias
                     "alarm_coverage": float(alarm[window].mean()),
                     "prefailure_alarm_coverage": float(alarm[pre].mean()) if pre.any() else np.nan,
                     "failure_alarm_coverage": float(alarm[active].mean()) if active.any() else np.nan})
    ev = pd.DataFrame(rows)
    if len(eps):
        is_true = [covered[(index >= s) & (index <= e)].any() for s, e in zip(eps["start"], eps["end"])]
        false_eps = int(len(eps) - sum(is_true))
    else:
        false_eps = 0
    days = max((index[-1] - index[0]).total_seconds() / 86400, 1e-9)
    summary = {
        "events_total": int(len(ev)),
        "events_early_warned": int(ev["early_warned"].sum()) if len(ev) else 0,
        "events_failure_detected": int(ev["failure_detected"].sum()) if len(ev) else 0,
        "events_combined_detected": int(ev["combined_detected"].sum()) if len(ev) else 0,
        "early_warning_recall": float(ev["early_warned"].mean()) if len(ev) else float("nan"),
        "failure_detection_recall": float(ev["failure_detected"].mean()) if len(ev) else float("nan"),
        "combined_event_recall": float(ev["combined_detected"].mean()) if len(ev) else float("nan"),
        "events_detected": int(ev["combined_detected"].sum()) if len(ev) else 0,  # legacy alias
        "event_recall": float(ev["combined_detected"].mean()) if len(ev) else float("nan"),
        "mean_lead_time_min": float(ev["lead_time_min"].mean()) if len(ev) else float("nan"),
        "mean_delay_min": float(ev["delay_min"].mean()) if len(ev) else float("nan"),
        "alarm_episodes": int(len(eps)),
        "false_alarm_episodes": false_eps,
        "false_alarm_episodes_per_day": false_eps / days,
    }
    return ev, summary


def weekly_metrics(index: pd.DatetimeIndex, y: np.ndarray, alarm: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "a": np.asarray(alarm).astype(int)}, index=index)
    rows = []
    for wk, g in df.groupby(pd.Grouper(freq="W-MON")):
        if len(g) == 0:
            continue
        tp = int(((g.y == 1) & (g.a == 1)).sum())
        fp = int(((g.y == 0) & (g.a == 1)).sum())
        fn = int(((g.y == 1) & (g.a == 0)).sum())
        neg = int((g.y == 0).sum())
        rows.append({"week": wk, "minutes": int(len(g)), "alarm_rate": g.a.mean(), "false_alarm_rate": fp / max(neg, 1),
                     "recall": tp / (tp + fn) if tp + fn else np.nan,
                     "precision": tp / (tp + fp) if tp + fp else np.nan, "positives": int(g.y.sum())})
    return pd.DataFrame(rows)
