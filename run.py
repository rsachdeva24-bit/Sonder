"""Sonder entry point.

    python run.py train        # full pipeline (Phases 1-8)
    python run.py dashboard    # launch the Streamlit dashboard
    python run.py infer --csv new_readings.csv   # score new raw readings with the saved models
    python run.py test         # unit tests
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def infer(csv_path: str, out_path: str) -> None:
    """Inference pipeline: raw MetroPT-format CSV -> 1-min features -> saved models -> alarms.

    Uses the scaler, detectors, thresholds and classifier saved by train.py; nothing is refit.
    At least ~60 minutes of history are needed for the rolling features to be meaningful.
    """
    import joblib
    import pandas as pd

    from src import data_processing as dp
    from src.anomaly_detection import alarms_from_scores
    from src.feature_engineering import build_features
    from src.utils import get_logger, load_config, load_json

    cfg = load_config()
    log = get_logger("sonder.infer")
    P = cfg["paths"]
    A, D = cfg["dataset"]["analog_sensors"], cfg["dataset"]["digital_sensors"]
    raw = dp.load_raw(csv_path, cfg["dataset"]["timestamp_col"])
    minute, _ = dp.clean_and_resample(raw, A, D, cfg["dataset"]["timestamp_col"],
                                      cfg["preprocessing"]["resample"], cfg["preprocessing"]["max_ffill_minutes"])
    fe = cfg["features"]
    X = build_features(minute, A, D, fe["rolling_windows"], fe["rolling_stats"], fe["diff_sensors"])
    scaler = joblib.load(Path(P["models"]) / "scaler.joblib")
    Z = scaler.transform(X)
    an = load_json(Path(P["results"]) / "anomaly_models.json")
    sup = load_json(Path(P["results"]) / "supervised_models.json")
    a = cfg["anomaly"]
    out = pd.DataFrame(index=X.index)
    for name in ("isolation_forest", "autoencoder"):
        det = joblib.load(Path(P["models"]) / f"{name}.joblib")
        s = det.score(Z, X.index)
        out[f"{name}_score"] = s
        out[f"{name}_alarm"] = alarms_from_scores(s, X.index, an[name]["threshold"],
                                                  a["persistence_minutes"], a["persistence_fraction"])
    rf = joblib.load(Path(P["models"]) / "random_forest.joblib")
    p = rf.predict_proba(Z)
    out["rf_failure_prob"] = p
    out["rf_warning"] = alarms_from_scores(p, X.index, sup["random_forest"]["threshold"],
                                           a["persistence_minutes"], a["persistence_fraction"])
    out.to_csv(out_path)
    log.info("Scored %d minutes -> %s (%d IF alarm min, %d RF warning min)", len(out), out_path,
             int(out["isolation_forest_alarm"].sum()), int(out["rf_warning"].sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "dashboard", "infer", "test"])
    ap.add_argument("--csv", help="raw CSV for `infer`")
    ap.add_argument("--out", default="results/inference_output.csv")
    ap.add_argument("--skip-lstm", action="store_true")
    a = ap.parse_args()
    if a.command == "train":
        cmd = [sys.executable, "train.py"] + (["--skip-lstm"] if a.skip_lstm else [])
        sys.exit(subprocess.call(cmd, cwd=ROOT))
    if a.command == "dashboard":
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard/Overview.py"], cwd=ROOT))
    if a.command == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT))
    if a.command == "infer":
        if not a.csv:
            ap.error("--csv is required for infer")
        infer(a.csv, a.out)


if __name__ == "__main__":
    main()
