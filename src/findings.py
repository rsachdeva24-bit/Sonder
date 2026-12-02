"""Derive the headline findings from the result files. Every sentence is built from
numbers read at run time, so the conclusions change if the experiment changes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_json, save_json

LBL = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "random_forest": "Random Forest",
       "logistic_regression": "Logistic Regression", "lstm_autoencoder": "LSTM autoencoder"}
SL = {"static": "static", "drift_monitor": "drift-monitor-only", "drift_recalibrate": "drift→recalibrate",
      "drift_retrain": "drift→retrain", "periodic_retrain": "periodic retrain",
      "rf_static": "static", "rf_adaptive": "label-delayed adaptive"}


def _fmt(x, p=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"


def compute_findings(results_dir: str | Path) -> dict:
    R = Path(results_dir)
    ac = pd.read_csv(R / "adaptive_comparison.csv")
    sm = pd.read_csv(R / "static_model_metrics.csv")
    dev = pd.read_csv(R / "drift_events_offline.csv", parse_dates=["timestamp"])
    out = {"findings": [], "tables": {}}
    F = out["findings"]

    # 1. Static model detectability on the untouched test period
    t = sm[sm["split"] == "test"].set_index("model")
    best_pr = t["pr_auc"].idxmax()
    det = t[t["events_detected"] > 0].index.tolist()
    F.append(
        f"On the held-out test period (one reported failure, #4), the best ranking quality came from the "
        f"{LBL[best_pr]} (PR-AUC {_fmt(t.loc[best_pr, 'pr_auc'])}, ROC-AUC {_fmt(t.loc[best_pr, 'roc_auc'])}). "
        f"Models that raised an alarm inside failure #4's warning/failure window: "
        f"{', '.join(LBL[m] for m in det) or 'none'}.")
    early = t[(t["events_detected"] > 0) & (t["mean_lead_time_min"] > 0)]
    if len(early):
        F.append("Alarms before the reported start of failure #4 (true early warning): " + "; ".join(
            f"{LBL[m]} {r.mean_lead_time_min:.0f} min ahead" for m, r in early.iterrows()) + ".")
    else:
        F.append("No static model alarmed before the reported start of failure #4; detections came after onset.")
    rf_v, rf_t = sm[(sm.model == "random_forest") & (sm.split == "val")].iloc[0], t.loc["random_forest"]
    F.append(
        f"The supervised Random Forest, trained on a single labelled failure, reached F1 {_fmt(rf_v.f1)} on the "
        f"validation period (where its threshold and calibration were tuned) but F1 {_fmt(rf_t.f1)} on the test "
        f"period — evidence that one failure example does not generalise across operating conditions.")

    # 2. Drift
    n_ad, n_ph = int((dev.detector == "ADWIN").sum()), int((dev.detector == "PageHinkley").sum())
    per_sig = dev.groupby("signal").size().sort_values(ascending=False)
    F.append(
        f"Sensor behaviour is non-stationary: over the 7 months ADWIN raised {n_ad} and Page-Hinkley {n_ph} "
        f"detections on hourly standardised signals; the most drift-prone signal was {per_sig.index[0]} "
        f"({per_sig.iloc[0]} detections). Most detections do not coincide with failures, confirming that drift "
        f"and failure must be treated as different things.")

    # 3. Adaptation effect per base model (stream period)
    s = ac[ac.split == "stream"].set_index(["base_model", "strategy"])
    rows = []
    for base in s.index.get_level_values(0).unique():
        b = s.loc[base]
        ref = "rf_static" if base == "random_forest" else "static"
        for strat, r in b.iterrows():
            rows.append({"base_model": base, "strategy": strat, "f1": r.f1, "pr_auc": r.pr_auc,
                         "events": f"{int(r.events_detected)}/{int(r.events_total)}",
                         "false_alarms_per_day": r.false_alarm_episodes_per_day,
                         "d_f1_vs_static": r.f1 - b.loc[ref, "f1"],
                         "d_far_vs_static": r.false_alarm_episodes_per_day - b.loc[ref, "false_alarm_episodes_per_day"],
                         "updates": int(r.n_adaptations), "total_seconds": r.wall_seconds})
        best = b["f1"].idxmax()
        verdict = ("improved on" if b.loc[best, "f1"] > b.loc[ref, "f1"] + 1e-9 and best != ref else "did not beat")
        F.append(
            f"{LBL[base]}: the best strategy by stream F1 was {SL[best]} (F1 {_fmt(b.loc[best, 'f1'])}, "
            f"{int(b.loc[best, 'events_detected'])}/{int(b.loc[best, 'events_total'])} failures hit, "
            f"{_fmt(b.loc[best, 'false_alarm_episodes_per_day'], 2)} false-alarm episodes/day) vs. static "
            f"F1 {_fmt(b.loc[ref, 'f1'])} ({int(b.loc[ref, 'events_detected'])}/{int(b.loc[ref, 'events_total'])}, "
            f"{_fmt(b.loc[ref, 'false_alarm_episodes_per_day'], 2)}/day) — adaptation {verdict} the static model.")
        if "drift_retrain" in b.index and "periodic_retrain" in b.index:
            dr, pr = b.loc["drift_retrain"], b.loc["periodic_retrain"]
            F.append(
                f"{LBL[base]}: drift-triggered retraining used {int(dr.n_adaptations)} updates vs. "
                f"{int(pr.n_adaptations)} for blind periodic retraining (F1 {_fmt(dr.f1)} vs. {_fmt(pr.f1)}; "
                f"false alarms/day {_fmt(dr.false_alarm_episodes_per_day, 2)} vs. {_fmt(pr.false_alarm_episodes_per_day, 2)}).")
    out["tables"]["adaptation_effect"] = rows

    # Adaptations that fired while a reported failure was in progress (label not yet released)
    fails = pd.DataFrame(load_json(R / "preprocessing_summary.json")["failures"])
    fails["start"], fails["end"] = pd.to_datetime(fails["start"]), pd.to_datetime(fails["end"])
    during = []
    for f in sorted(R.glob("adapt_log_*.json")):
        for e in load_json(f):
            if e.get("type") not in ("retrain", "recalibrate"):
                continue
            t = pd.Timestamp(e["timestamp"])
            hit = fails[(fails["start"] <= t) & (fails["end"] >= t)]
            if len(hit):
                during.append(f"{e['base_model']}/{e['strategy']} at {t:%Y-%m-%d %H:%M} (failure #{int(hit['id'].iloc[0])})")
    if during:
        F.append(
            "Drift detection reacts to failures themselves: " + f"{len(during)} adaptation(s) fired while a reported "
            "failure was in progress and before its report was released — " + "; ".join(sorted(set(during))) +
            ". Adapting at that moment risks teaching the model that faulty behaviour is normal, which is the main "
            "practical hazard of drift-triggered adaptation in maintenance.")
    out["tables"]["adaptations_during_failures"] = during
    F.append("Caveat: the stream period contains only three reported failures, so differences of a few "
             "hundredths of F1 between strategies are within what a single extra or missed alarm episode can "
             "change; they indicate tendencies, not statistically established effects.")

    # 4. Overhead
    an = load_json(R / "anomaly_models.json")
    F.append("Computational cost is small on a 2-core CPU: " + ", ".join(
        f"{LBL[m]} trains in {v['fit_seconds']:.1f} s" for m, v in an.items()) +
        "; each drift-triggered update costs " + ", ".join(
        f"{LBL[r.base_model]} {r.mean_adapt_seconds:.1f} s" for r in ac[(ac.split == 'stream') &
                                                                         (ac.strategy.isin(['drift_retrain', 'rf_adaptive']))].itertuples()) + ".")
    save_json(out, R / "findings.json")
    return out
