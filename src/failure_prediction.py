"""Supervised early-warning models (Random Forest, Logistic Regression).

Target: y_warn (1 from `warning_horizon_hours` before a reported failure until its end).
Only the training period's labels are used to fit; the validation period is used for
probability calibration and threshold selection; the test period is untouched.

Class imbalance: positives are rare (<1% of minutes). We keep every positive minute,
subsample negatives chronologically-uniformly, and use balanced class weights.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

try:  # sklearn >= 1.6
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover
    FrozenEstimator = None


def balanced_subsample(y: np.ndarray, max_rows: int, seed: int = 42) -> np.ndarray:
    """Indices keeping all positives and a uniform random subset of negatives."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_neg = max(0, min(len(neg), max_rows - len(pos)))
    neg = rng.choice(neg, n_neg, replace=False) if n_neg < len(neg) else neg
    return np.sort(np.concatenate([pos, neg]))


def build_classifier(name: str, cfg: dict, seed: int = 42):
    s = cfg["supervised"]
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **s["random_forest"])
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, **s["logistic_regression"])
    raise ValueError(name)


class FailurePredictor:
    """Classifier + optional probability calibration + decision threshold."""

    supports_online_update = False  # batch models; adaptation = retrain with new labels

    def __init__(self, name: str, cfg: dict, seed: int = 42):
        self.name, self.cfg, self.seed = name, cfg, seed
        self.model = build_classifier(name, cfg, seed)
        self.calibrated = None
        self.threshold = 0.5
        self.is_calibrated = False

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "FailurePredictor":
        if y.sum() == 0:
            raise ValueError("No positive (pre-failure) examples in training data")
        idx = balanced_subsample(y, self.cfg["supervised"]["max_train_rows"], self.seed)
        self.model.fit(Z[idx], y[idx])
        self.calibrated, self.is_calibrated = None, False
        return self

    def raw_score(self, Z: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(Z)[:, 1]

    def calibrate(self, Z_val: np.ndarray, y_val: np.ndarray) -> bool:
        """Platt (sigmoid) calibration on held-out validation data. Returns success."""
        if FrozenEstimator is None or y_val.sum() == 0 or y_val.sum() == len(y_val):
            return False
        self.calibrated = CalibratedClassifierCV(FrozenEstimator(self.model), method="sigmoid")
        self.calibrated.fit(Z_val, y_val)
        self.is_calibrated = True
        return True

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        """Calibrated probability if calibration succeeded, else the raw (uncalibrated) score."""
        if self.calibrated is not None:
            return self.calibrated.predict_proba(Z)[:, 1]
        return self.raw_score(Z)

    def select_threshold(self, scores: np.ndarray, y: np.ndarray) -> float:
        """F1-optimal threshold on validation data."""
        p, r, t = precision_recall_curve(y, scores)
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        best = int(np.nanargmax(f1[:-1])) if len(t) else 0
        self.threshold = float(t[best]) if len(t) else 0.5
        return self.threshold
