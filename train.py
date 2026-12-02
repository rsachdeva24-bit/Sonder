"""Sonder training & experiment pipeline (Phases 1-8).

    python train.py                # full run
    python train.py --skip-lstm    # faster run without the LSTM autoencoder

Outputs land in data/processed, models/ and results/. The dashboard and report read
only these files; nothing displayed anywhere is hardcoded.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import data_processing as dp
from src.adaptive_learning import StreamSimulator, SupervisedLearner, UnsupervisedLearner
from src.anomaly_detection import alarms_from_scores, build_detector, threshold_from_normal
from src.drift_detection import hourly_signals, ks_drift_table, run_detectors
from src.evaluation import classification_metrics, event_metrics, weekly_metrics
from src.explainability import explain_alarm, global_importance, sensor_rollup, tree_shap
from src.feature_engineering import FeatureScaler, build_features
from src.failure_prediction import FailurePredictor
from src.utils import get_logger, load_config, save_json, set_seed


def evaluate_block(name, index, y, alarm, score, failures, horizon):
    pm = classification_metrics(y, alarm, score)
    ev, es = event_metrics(index, alarm, failures, horizon)
    return {"model": name, **pm, **es}, ev


def main(args):
    cfg = load_config(args.config)
    P = cfg["paths"]
    log = get_logger("sonder", P["logs"])
    set_seed(cfg["seed"])
    timings = {}
    T = time.perf_counter()

    # ------------------------------------------------------------------ Phase 1: ingestion
    log.info("Phase 1: ingestion & inspection")
    raw_path = dp.ensure_dataset(P["raw_csv"])
    raw = dp.load_raw(raw_path, cfg["dataset"]["timestamp_col"])
    inspection = dp.inspect_raw(raw, cfg["dataset"]["timestamp_col"])
    inspection["file"] = str(raw_path.name)
    save_json(inspection, f"{P['results']}/dataset_inspection.json")
    log.info("Raw: %d rows x %d cols, %s -> %s", inspection["n_rows"], inspection["n_columns"],
             inspection["start"], inspection["end"])

    # ------------------------------------------------------------------ Phase 2: preprocessing
    log.info("Phase 2: cleaning, resampling, labels, split, features")
    A, D = cfg["dataset"]["analog_sensors"], cfg["dataset"]["digital_sensors"]
    minute, clean_stats = dp.clean_and_resample(raw, A, D, cfg["dataset"]["timestamp_col"],
                                                cfg["preprocessing"]["resample"],
                                                cfg["preprocessing"]["max_ffill_minutes"])
    del raw
    failures = dp.failure_table(cfg)
    H = cfg["labels"]["warning_horizon_hours"]
    minute = dp.add_labels(minute, failures, H)
    minute["split"] = dp.chronological_split(minute, cfg["split"]["train_end"], cfg["split"]["val_end"])
    fe = cfg["features"]
    feats = build_features(minute, A, D, fe["rolling_windows"], fe["rolling_stats"], fe["diff_sensors"])
    feat_cols = list(feats.columns)
    data = pd.concat([feats, minute[["y_fail", "y_prefail", "y_warn", "event_id", "split", "n_samples"]]], axis=1)
    data.to_parquet(f"{P['processed']}/features.parquet")
    minute.to_parquet(f"{P['processed']}/minute_data.parquet")

    split = data["split"].values
    is_tr, is_va, is_te = split == "train", split == "val", split == "test"
    y = data["y_warn"].values.astype(int)
    idx = data.index
    split_info = {s: {"start": str(idx[m][0]), "end": str(idx[m][-1]), "minutes": int(m.sum()),
                      "warn_minutes": int(y[m].sum()),
                      "failures": sorted(int(e) for e in set(data.loc[m, "event_id"]) if e)}
                  for s, m in (("train", is_tr), ("val", is_va), ("test", is_te))}
    save_json({"cleaning": clean_stats, "splits": split_info, "n_features": len(feat_cols),
               "feature_names": feat_cols, "failures": failures.astype(str).to_dict(orient="records")},
              f"{P['results']}/preprocessing_summary.json")
    log.info("Splits: %s", {k: (v["minutes"], v["failures"]) for k, v in split_info.items()})

    # scaler fit on TRAIN rows outside known failure windows only
    train_normal = is_tr & (y == 0)
    scaler = FeatureScaler().fit(data.loc[train_normal, feat_cols])
    Z = scaler.transform(data[feat_cols])
    import joblib
    joblib.dump(scaler, f"{P['models']}/scaler.joblib")

    rows_metrics, rows_events = [], []
    score_frame = pd.DataFrame(index=idx)
    an = cfg["anomaly"]
    unsup_meta = {}

    # ------------------------------------------------------------------ Phase 3/4: anomaly models
    models_to_run = ["isolation_forest", "autoencoder"] + ([] if args.skip_lstm else ["lstm_autoencoder"])
    raw_cols = [c for c in A + D if c in feat_cols]
    raw_pos = [feat_cols.index(c) for c in raw_cols]
    for name in models_to_run:
        log.info("Phase 3/4: training %s", name)
        det = build_detector(name, cfg, cfg["seed"])
        Zm = Z[:, raw_pos] if name == "lstm_autoencoder" else Z
        t0 = time.perf_counter()
        det.fit(Zm[train_normal], idx[train_normal])
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        s = det.score(Zm, idx)
        score_s = time.perf_counter() - t0
        thr = threshold_from_normal(s[train_normal], an["threshold_quantile"])
        alarm = alarms_from_scores(s, idx, thr, an["persistence_minutes"], an["persistence_fraction"])
        det.save(f"{P['models']}/{name}.joblib")
        score_frame[f"{name}_score"] = s
        score_frame[f"{name}_alarm"] = alarm
        unsup_meta[name] = {"threshold": thr, "fit_seconds": fit_s, "score_seconds": score_s,
                            "train_loss": getattr(det, "history", [])}
        for part, m in (("val", is_va), ("test", is_te)):
            r, ev = evaluate_block(name, idx[m], y[m], alarm[m], s[m], failures, H)
            rows_metrics.append({**r, "split": part, "family": "unsupervised",
                                 "fit_seconds": fit_s, "score_seconds": score_s})
            rows_events += [{**e, "model": name, "split": part} for e in ev.to_dict("records")]
        if name == "autoencoder":
            ae_err = det.reconstruction_errors(Z)
    save_json(unsup_meta, f"{P['results']}/anomaly_models.json")

    # ------------------------------------------------------------------ Phase 3: supervised
    log.info("Phase 3: supervised early-warning models")
    sup = {}
    for name in ("random_forest", "logistic_regression"):
        fp = FailurePredictor(name, cfg, cfg["seed"])
        t0 = time.perf_counter()
        fp.fit(Z[is_tr], y[is_tr])
        fit_s = time.perf_counter() - t0
        calibrated = fp.calibrate(Z[is_va], y[is_va])
        p = fp.predict_proba(Z)
        fp.select_threshold(p[is_va], y[is_va])
        alarm = alarms_from_scores(p, idx, fp.threshold, an["persistence_minutes"], an["persistence_fraction"])
        joblib.dump(fp, f"{P['models']}/{name}.joblib")
        score_frame[f"{name}_prob"] = p
        score_frame[f"{name}_alarm"] = alarm
        sup[name] = {"threshold": fp.threshold, "calibrated": calibrated, "fit_seconds": fit_s}
        for part, m in (("val", is_va), ("test", is_te)):
            r, ev = evaluate_block(name, idx[m], y[m], alarm[m], p[m], failures, H)
            rows_metrics.append({**r, "split": part, "family": "supervised", "fit_seconds": fit_s,
                                 "note": "threshold & calibration chosen on val" if part == "val" else ""})
            rows_events += [{**e, "model": name, "split": part} for e in ev.to_dict("records")]
        if name == "random_forest":
            rf = fp
    save_json(sup, f"{P['results']}/supervised_models.json")
    score_frame.to_parquet(f"{P['results']}/static_scores.parquet")
    pd.DataFrame(rows_metrics).to_csv(f"{P['results']}/static_model_metrics.csv", index=False)
    pd.DataFrame(rows_events).to_csv(f"{P['results']}/static_model_events.csv", index=False)
    timings["static_models"] = time.perf_counter() - T

    # ------------------------------------------------------------------ Phase 5: drift (offline view)
    log.info("Phase 5: drift detection over the full timeline")
    mon = [c for c in cfg["drift"]["monitor_sensors"] if c in data.columns]
    sig = hourly_signals(data, mon, train_normal)
    s_if = pd.Series(score_frame["isolation_forest_score"].values, index=idx)
    mu, sd = s_if[train_normal].mean(), s_if[train_normal].std()
    sig["model_score"] = ((s_if - mu) / sd).resample("1h").mean()
    sig.to_parquet(f"{P['results']}/drift_signals.parquet")
    drift_events = run_detectors(sig, cfg)
    drift_events.to_csv(f"{P['results']}/drift_events_offline.csv", index=False)
    ks = ks_drift_table(minute, mon, cfg["drift"]["ks_reference_days"], cfg["drift"]["ks_window_days"])
    ks.to_csv(f"{P['results']}/ks_drift.csv", index=False)
    log.info("Offline drift detections: %s", drift_events.groupby("detector").size().to_dict())

    # ------------------------------------------------------------------ Phase 6: adaptive stream
    log.info("Phase 6: adaptive learning stream simulation")
    sim = StreamSimulator(data, feat_cols, failures, cfg)
    stream_mask = ~is_tr
    sidx = idx[stream_mask]
    stream_rows, stream_events, stream_scores, weekly = [], [], pd.DataFrame(index=sidx), []
    runs = []
    for model_name in [cfg["adaptive"]["primary_model"]] + cfg["adaptive"]["also_compare"]:
        for strat in ("static", "drift_monitor", "drift_recalibrate", "drift_retrain", "periodic_retrain"):
            runs.append((model_name, strat, lambda m=model_name: UnsupervisedLearner(m, cfg, feat_cols, cfg["seed"])))
    for strat in ("rf_static", "rf_adaptive"):
        runs.append(("random_forest", strat, lambda: SupervisedLearner(cfg, feat_cols, cfg["seed"])))

    for model_name, strat, make in runs:
        res = sim.run(strat, make, model_name)
        sc = res.scores[stream_mask]
        th = res.thresholds[stream_mask]
        alarm = alarms_from_scores(sc, sidx, th, an["persistence_minutes"], an["persistence_fraction"])
        margin = sc / th  # comparable across model versions whose score scales differ
        key = f"{model_name}|{strat}"
        stream_scores[f"{key}|margin"] = margin.astype("float32")
        stream_scores[f"{key}|alarm"] = alarm
        for part, m in (("stream", np.ones(len(sidx), bool)), ("test", data.loc[stream_mask, "split"].values == "test")):
            r, ev = evaluate_block(key, sidx[m], y[stream_mask][m], alarm[m], margin[m], failures, H)
            stream_rows.append({**r, "split": part, "base_model": model_name, "strategy": strat,
                                "n_adaptations": res.n_adaptations,
                                "total_adapt_seconds": float(np.sum(res.adapt_seconds)),
                                "mean_adapt_seconds": float(np.mean(res.adapt_seconds)) if res.adapt_seconds else 0.0,
                                "wall_seconds": res.wall_seconds})
            stream_events += [{**e, "model": key, "split": part} for e in ev.to_dict("records")]
        wk = weekly_metrics(sidx, y[stream_mask], alarm)
        wk["model"] = key
        weekly.append(wk)
        for e in res.events:
            e.update({"base_model": model_name, "strategy": strat})
        save_json(res.events, f"{P['results']}/adapt_log_{model_name}_{strat}.json")

    pd.DataFrame(stream_rows).to_csv(f"{P['results']}/adaptive_comparison.csv", index=False)
    pd.DataFrame(stream_events).to_csv(f"{P['results']}/adaptive_events.csv", index=False)
    pd.concat(weekly).to_csv(f"{P['results']}/weekly_metrics.csv", index=False)
    stream_scores.to_parquet(f"{P['results']}/stream_scores.parquet")
    timings["adaptive"] = time.perf_counter() - T - timings["static_models"]

    # ------------------------------------------------------------------ Phase 7: explainability
    log.info("Phase 7: explainability")
    rng = np.random.default_rng(cfg["seed"])
    eval_pos = np.flatnonzero(~is_tr)
    pos_pos = eval_pos[y[eval_pos] == 1]
    sample = np.sort(np.concatenate([rng.choice(eval_pos, min(1500, len(eval_pos)), replace=False),
                                     rng.choice(pos_pos, min(500, len(pos_pos)), replace=False)]))
    rf_shap = tree_shap(rf.model, Z[sample], feat_cols, positive_class=1)
    rf_imp = global_importance(rf_shap, feat_cols)
    rf_imp.to_csv(f"{P['results']}/shap_rf_importance.csv", index=False)
    sensor_rollup(rf_imp, "mean_abs_shap").to_csv(f"{P['results']}/shap_rf_sensor.csv", index=False)
    pd.DataFrame(rf_shap, columns=feat_cols, index=idx[sample]).to_parquet(f"{P['results']}/shap_rf_values.parquet")
    pd.DataFrame(Z[sample], columns=feat_cols, index=idx[sample]).to_parquet(f"{P['results']}/shap_rf_features.parquet")

    iso = build_detector("isolation_forest", cfg).load(f"{P['models']}/isolation_forest.joblib")
    small = np.sort(rng.choice(sample, min(400, len(sample)), replace=False))
    if_shap = tree_shap(iso.model, Z[small], feat_cols, positive_class=None)
    if_imp = global_importance(if_shap, feat_cols)
    if_imp.to_csv(f"{P['results']}/shap_if_importance.csv", index=False)
    sensor_rollup(if_imp, "mean_abs_shap").to_csv(f"{P['results']}/shap_if_sensor.csv", index=False)

    # Local explanations: peak minute of every alarm episode of static IF (stream) + RF (test)
    from src.evaluation import alarm_episodes
    explanations = []
    for model_key, alarm_col, score_col, thr in (
        ("isolation_forest", "isolation_forest_alarm", "isolation_forest_score", unsup_meta["isolation_forest"]["threshold"]),
        ("random_forest", "random_forest_alarm", "random_forest_prob", sup["random_forest"]["threshold"]),
    ):
        al = score_frame[alarm_col].values
        eps = alarm_episodes(idx[~is_tr], al[~is_tr])
        eps = eps.sort_values("minutes", ascending=False).head(40)
        for _, ep in eps.iterrows():
            w = np.flatnonzero((idx >= ep["start"]) & (idx <= ep["end"]))
            peak = w[np.nanargmax(score_frame[score_col].values[w])]
            if_row = tree_shap(iso.model, Z[[peak]], feat_cols, positive_class=None)[0]
            rf_row = tree_shap(rf.model, Z[[peak]], feat_cols, positive_class=1)[0]
            exp = explain_alarm(idx[peak], Z[peak], feat_cols, if_shap_row=if_row, ae_err_row=ae_err[peak],
                                rf_shap_row=rf_row, rf_prob=float(score_frame["random_forest_prob"].values[peak]),
                                rf_calibrated=sup["random_forest"]["calibrated"],
                                anomaly_score=float(score_frame[score_col].values[peak]), threshold=thr)
            ev_id = int(data["event_id"].values[w].max())
            exp.update({"source_model": model_key, "episode_start": str(ep["start"]),
                        "episode_end": str(ep["end"]), "episode_minutes": int(ep["minutes"]),
                        "overlaps_failure_id": ev_id or None, "split": str(split[peak])})
            explanations.append(exp)
    save_json(explanations, f"{P['results']}/alarm_explanations.json")

    # ------------------------------------------------------------------ Phase 8: figures + summary
    log.info("Phase 8: figures")
    from src.visualization import make_all_figures
    make_all_figures(cfg)
    timings["total"] = time.perf_counter() - T
    save_json({"timings_seconds": timings, "completed": pd.Timestamp.now().isoformat()},
              f"{P['results']}/run_info.json")
    log.info("Done in %.1f min", timings["total"] / 60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-lstm", action="store_true")
    main(ap.parse_args())
