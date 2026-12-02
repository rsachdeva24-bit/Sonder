"""Explainability: SHAP for tree models, reconstruction-error attribution for the
autoencoder, and deviation-from-normal (z-score) analysis for every alarm.

Scaled features are z-scores relative to the training period, so |z| directly answers
"which readings changed significantly compared with normal operation".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _as_2d_shap(values, positive_class: int = 1) -> np.ndarray:
    v = np.asarray(values)
    if v.ndim == 3:  # (n, features, classes)
        v = v[..., positive_class]
    return v


def tree_shap(model, Z: np.ndarray, feature_names: list[str], positive_class: int | None = 1) -> np.ndarray:
    """SHAP values (n, f). For classifiers returns the positive-class contributions."""
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(Z, check_additivity=False) if positive_class is not None \
        else explainer.shap_values(Z)
    if isinstance(vals, list):
        vals = vals[positive_class or 0]
    return _as_2d_shap(vals)


def global_importance(shap_values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    imp = np.abs(shap_values).mean(axis=0)
    return (pd.DataFrame({"feature": feature_names, "mean_abs_shap": imp})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def sensor_of(feature: str) -> str:
    """Map an engineered feature back to its physical sensor."""
    return feature.split("_")[0] if not feature.startswith(("DV_", "Oil_", "Motor_", "Pressure_", "Caudal_")) \
        else "_".join(feature.split("_")[:2])


def sensor_rollup(importance: pd.DataFrame, value_col: str) -> pd.DataFrame:
    df = importance.copy()
    df["sensor"] = df["feature"].map(sensor_of)
    return df.groupby("sensor")[value_col].sum().sort_values(ascending=False).reset_index()


def explain_alarm(
    ts: pd.Timestamp,
    z_row: np.ndarray,
    feature_names: list[str],
    if_shap_row: np.ndarray | None = None,
    ae_err_row: np.ndarray | None = None,
    rf_shap_row: np.ndarray | None = None,
    rf_prob: float | None = None,
    rf_calibrated: bool = False,
    anomaly_score: float | None = None,
    threshold: float | None = None,
    top_k: int = 6,
) -> dict:
    """Human-readable explanation for one alarm minute."""
    def top(vals, k=top_k, signed=True):
        order = np.argsort(-np.abs(vals))[:k]
        return [{"feature": feature_names[i], "value": float(vals[i])} for i in order]

    out = {
        "timestamp": str(ts),
        "anomaly_score": None if anomaly_score is None else float(anomaly_score),
        "threshold": None if threshold is None else float(threshold),
        "score_to_threshold": None if not threshold else float(anomaly_score / threshold),
        "largest_deviations_z": top(z_row),
    }
    if if_shap_row is not None:
        # IsolationForest SHAP explains the path-length output; negative = more anomalous.
        out["isolation_forest_shap"] = top(-if_shap_row)
    if ae_err_row is not None:
        share = ae_err_row / max(ae_err_row.sum(), 1e-12)
        out["autoencoder_error_share"] = top(share)
    if rf_shap_row is not None:
        out["random_forest_shap"] = top(rf_shap_row)
        out["failure_probability"] = None if rf_prob is None else float(rf_prob)
        out["probability_is_calibrated"] = bool(rf_calibrated)
    return out
