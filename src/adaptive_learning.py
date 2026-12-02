"""Adaptive learning: a prequential (test-then-train) stream simulation.

The stream period (everything after the training split) is replayed hour by hour.
Each strategy starts from the same model trained on the training period:

    static            never changes.
    drift_monitor     runs ADWIN + Page-Hinkley and logs "model may be unreliable" flags,
                      but never changes the model (predictions identical to static).
    drift_recalibrate on a confirmed drift, re-estimates only the alarm threshold from
                      recent presumed-normal data (cheap, no retraining).
    drift_retrain     on a confirmed drift, refits scaler + model (+ threshold) on recent
                      presumed-normal data.
    periodic_retrain  control: refits on a fixed schedule regardless of drift.

Supervised track (Random Forest):
    rf_static         trained once on the training labels.
    rf_adaptive       retrains on all labels released so far when (a) a new maintenance
                      report becomes available (label delay applied) or (b) sensor drift
                      is confirmed, subject to the cooldown.

Online vs periodic: none of these models is updated per sample. ADWIN / Page-Hinkley are
genuinely online (O(1)/O(log W) per observation). Model updates are event-triggered batch
refits on a sliding window; the autoencoder supports warm-start fine-tuning but we refit
for a like-for-like comparison.

Safeguards against learning the failure as "normal":
    * minutes inside failure/warning windows whose report has been released are excluded;
    * minutes the current model scores above its threshold are excluded;
    * a cooldown prevents repeated retraining on every small fluctuation.
Unreleased failures can still leak into a retraining window; this is a real-world risk we
measure rather than hide.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .anomaly_detection import build_detector, threshold_from_normal
from .drift_detection import StreamingDriftMonitor
from .feature_engineering import FeatureScaler
from .failure_prediction import FailurePredictor
from .utils import get_logger

log = get_logger("sonder.adaptive")


# =========================================================================== learners
class UnsupervisedLearner:
    """Scaler + anomaly detector + quantile threshold, refittable on any window."""

    def __init__(self, model_name: str, cfg: dict, feat_cols: list[str], seed: int = 42):
        self.model_name, self.cfg, self.feat_cols, self.seed = model_name, cfg, feat_cols, seed
        self.q = cfg["anomaly"]["threshold_quantile"]

    def fit(self, X: pd.DataFrame, y_known: np.ndarray | None = None,
            X_threshold: pd.DataFrame | None = None) -> None:
        """Fit on X. The threshold is estimated on `X_threshold` when given: the fitting data
        excludes alarmed minutes, and a quantile of that truncated set would be biased low."""
        self.scaler = FeatureScaler().fit(X[self.feat_cols])
        Z = self.scaler.transform(X[self.feat_cols])
        self.model = build_detector(self.model_name, self.cfg, self.seed).fit(Z, X.index)
        ref = self.model.score(Z, X.index)
        thr_scores = ref if X_threshold is None else self.score(X_threshold)
        self.threshold = threshold_from_normal(thr_scores, self.q)
        self.ref_score_mu = float(np.nanmean(ref))
        self.ref_score_sd = float(np.nanstd(ref) or 1.0)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.score(self.scaler.transform(X[self.feat_cols]), X.index)


class SupervisedLearner:
    """Scaler + Random Forest early-warning classifier (decision threshold 0.5 on the
    class-balanced probability, since no labelled validation data exists inside the stream)."""

    def __init__(self, cfg: dict, feat_cols: list[str], seed: int = 42):
        self.cfg, self.feat_cols, self.seed = cfg, feat_cols, seed
        self.threshold = 0.5

    def fit(self, X: pd.DataFrame, y_known: np.ndarray) -> None:
        self.scaler = FeatureScaler().fit(X[self.feat_cols])
        Z = self.scaler.transform(X[self.feat_cols])
        self.model = FailurePredictor("random_forest", self.cfg, self.seed).fit(Z, y_known)
        ref = self.model.raw_score(Z)
        self.ref_score_mu = float(ref.mean())
        self.ref_score_sd = float(ref.std() or 1.0)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.raw_score(self.scaler.transform(X[self.feat_cols]))


# =========================================================================== results
@dataclass
class StreamResult:
    strategy: str
    model: str
    scores: np.ndarray
    thresholds: np.ndarray
    above: np.ndarray
    events: list = field(default_factory=list)       # drift / adaptation log
    adapt_seconds: list = field(default_factory=list)
    wall_seconds: float = 0.0
    n_adaptations: int = 0


# =========================================================================== simulator
class StreamSimulator:
    def __init__(self, data: pd.DataFrame, feat_cols: list[str], failures: pd.DataFrame, cfg: dict):
        """`data` holds features + y_warn + split, indexed by minute, chronologically sorted."""
        self.data, self.feat_cols, self.cfg = data, feat_cols, cfg
        self.failures = failures
        self.ad = cfg["adaptive"]
        self.monitor_cols = [c for c in cfg["drift"]["monitor_sensors"] if c in data.columns]
        self.delay = pd.Timedelta(hours=cfg["labels"]["label_delay_hours"])
        self.horizon = pd.Timedelta(hours=cfg["labels"]["warning_horizon_hours"])
        self.train_mask = (data["split"] == "train").values
        self.stream_idx = np.flatnonzero(~self.train_mask)
        idx = data.index
        hours = idx[self.stream_idx].floor("1h")
        self.hour_starts = np.flatnonzero(np.r_[True, hours[1:] != hours[:-1]]) + self.stream_idx[0]
        self.hour_bounds = np.r_[self.hour_starts, len(data)]
        # times when each maintenance report becomes available to the learner
        self.release_times = [(f["end"] + self.delay, f["id"]) for _, f in failures.iterrows()]

    # ---------------------------------------------------------------- helpers
    def released_label_mask(self, upto: pd.Timestamp) -> np.ndarray:
        """y_warn restricted to failures whose report is released by `upto`."""
        known = np.zeros(len(self.data), dtype=bool)
        idx = self.data.index
        for _, f in self.failures.iterrows():
            if f["end"] + self.delay <= upto:
                known |= (idx >= f["start"] - self.horizon) & (idx <= f["end"])
        return known

    def normal_window(self, t: pd.Timestamp, days: int, above: np.ndarray, pos_now: int,
                      exclude_alarmed: bool = True) -> np.ndarray:
        """Row positions of presumed-normal minutes in [t - days, t).

        Released failure windows are always excluded. Minutes above the current threshold are
        excluded from MODEL FITTING data only; threshold estimation must see them, otherwise
        every recalibration truncates the upper tail and ratchets the threshold downwards
        (a bias we observed in an earlier run and corrected).
        """
        idx = self.data.index
        lo = idx.searchsorted(t - pd.Timedelta(days=days))
        rows = np.arange(lo, pos_now)
        keep = ~self.released_label_mask(t)[rows]
        if exclude_alarmed and self.ad["exclude_alarmed_minutes"]:
            keep &= ~above[rows]
        return rows[keep]

    def _initial_fit(self, learner) -> float:
        rows = np.flatnonzero(self.train_mask)
        t_end = self.data.index[rows[-1]]
        y_known = self.released_label_mask(t_end + pd.Timedelta(minutes=1))[rows].astype(int)
        X = self.data.iloc[rows]
        t0 = time.perf_counter()
        if isinstance(learner, SupervisedLearner):
            learner.fit(X, y_known)
        else:
            learner.fit(X.iloc[y_known == 0])
        self._set_reference(learner, X.iloc[y_known == 0])
        return time.perf_counter() - t0

    def _set_reference(self, learner, X_ref: pd.DataFrame) -> None:
        learner.mon_mu = X_ref[self.monitor_cols].mean()
        learner.mon_sd = X_ref[self.monitor_cols].std().replace(0, 1.0)

    # ---------------------------------------------------------------- main loop
    def run(self, strategy: str, make_learner, model_name: str) -> StreamResult:
        t_wall = time.perf_counter()
        n = len(self.data)
        idx = self.data.index
        learner = make_learner()
        init_s = self._initial_fit(learner)
        log.info("[%s/%s] initial fit %.1fs", model_name, strategy, init_s)

        scores = np.full(n, np.nan)
        thr = np.full(n, np.nan)
        above = np.zeros(n, dtype=bool)
        res = StreamResult(strategy, model_name, scores, thr, above)

        uses_drift = strategy in ("drift_monitor", "drift_recalibrate", "drift_retrain", "rf_adaptive")
        adapts_on_drift = strategy in ("drift_recalibrate", "drift_retrain", "rf_adaptive")
        monitor = StreamingDriftMonitor(self.cfg, self.monitor_cols + ["model_score"]) if uses_drift else None

        def rescore(from_pos: int):
            X = self.data.iloc[from_pos:]
            scores[from_pos:] = learner.score(X)
            thr[from_pos:] = learner.threshold

        rescore(self.stream_idx[0])
        last_adapt = idx[self.stream_idx[0]]
        cooldown = pd.Timedelta(days=self.ad["cooldown_days"])
        periodic = pd.Timedelta(days=self.ad["periodic_every_days"])
        released_seen = {fid for t, fid in self.release_times if t <= idx[self.stream_idx[0]]}

        for h in range(len(self.hour_starts)):
            a, b = self.hour_bounds[h], self.hour_bounds[h + 1]
            above[a:b] = np.nan_to_num(scores[a:b], nan=-np.inf) > thr[a:b]
            t_next = idx[b - 1] + pd.Timedelta(minutes=1)  # decisions happen after the hour

            trigger, reason = False, ""
            if monitor is not None:
                Xh = self.data.iloc[a:b]
                vals = ((Xh[self.monitor_cols].mean() - learner.mon_mu) / learner.mon_sd).to_dict()
                vals["model_score"] = (np.nanmean(scores[a:b]) - learner.ref_score_mu) / learner.ref_score_sd
                fired = monitor.update(vals)
                for d, s in fired:
                    res.events.append({"timestamp": idx[a], "type": "drift", "detector": d, "signal": s})
                n_signals = len({s for _, s in fired})
                if adapts_on_drift and n_signals >= self.ad["min_detectors_agree"]:
                    trigger, reason = True, f"drift on {n_signals} signals"

            if strategy == "rf_adaptive":
                new = {fid for t, fid in self.release_times if t <= t_next} - released_seen
                if new:
                    trigger, reason = True, f"new maintenance report(s) {sorted(new)} released"
                    released_seen |= new
                    last_adapt = t_next - cooldown  # new labels bypass the cooldown
            if strategy == "periodic_retrain" and t_next - last_adapt >= periodic:
                trigger, reason = True, "schedule"

            if trigger and (t_next - last_adapt >= cooldown or strategy == "periodic_retrain") and b < n:
                ok = self._adapt(strategy, learner, t_next, b, above, res, reason)
                if ok:
                    last_adapt = t_next
                    rescore(b)
                    if monitor is not None:
                        monitor.reset()
            elif trigger:
                res.events.append({"timestamp": t_next, "type": "adapt_skipped", "reason": reason + " (cooldown)"})

        res.wall_seconds = time.perf_counter() - t_wall
        res.n_adaptations = len(res.adapt_seconds)
        log.info("[%s/%s] done: %d adaptations, %.1fs", model_name, strategy, res.n_adaptations, res.wall_seconds)
        return res

    def _adapt(self, strategy, learner, t, pos, above, res, reason) -> bool:
        t0 = time.perf_counter()
        if strategy == "drift_recalibrate":
            rows = self.normal_window(t, self.ad["recalibration_window_days"], above, pos, exclude_alarmed=False)
            if len(rows) < 1440:
                return False
            s = learner.score(self.data.iloc[rows])
            learner.threshold = threshold_from_normal(s, learner.q)
            kind = "recalibrate"
        elif strategy == "rf_adaptive":
            known = self.released_label_mask(t)
            rows = np.arange(0, pos)
            # unlabeled-but-unreleased minutes in the last `delay` are left out (label unknown)
            rows = rows[self.data.index[rows] < t - self.delay]
            y = known[rows].astype(int)
            X = self.data.iloc[rows]
            learner.fit(X, y)
            self._set_reference(learner, X.iloc[y == 0].iloc[-30 * 1440:])
            kind = "retrain"
        else:  # drift_retrain / periodic_retrain
            rows = self.normal_window(t, self.ad["retrain_window_days"], above, pos)
            if len(rows) < 3 * 1440:
                res.events.append({"timestamp": t, "type": "adapt_skipped", "reason": "too little normal data"})
                return False
            X = self.data.iloc[rows]
            thr_rows = self.normal_window(t, self.ad["retrain_window_days"], above, pos, exclude_alarmed=False)
            learner.fit(X, X_threshold=self.data.iloc[thr_rows])
            self._set_reference(learner, X)
            kind = "retrain"
        dt = time.perf_counter() - t0
        res.adapt_seconds.append(dt)
        res.events.append({"timestamp": t, "type": kind, "reason": reason, "seconds": dt,
                           "threshold": float(learner.threshold)})
        return True
