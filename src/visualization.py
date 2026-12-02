"""Static figures (PNG) for the report. Every figure is drawn from files written by
train.py - no values are hardcoded."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import load_json  # noqa: E402

# Validated categorical order (fixed, never cycled) + neutral inks
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAIL_SHADE, WARN_SHADE = "#e34948", "#eda100"
STRAT_ORDER = ["static", "drift_monitor", "drift_recalibrate", "drift_retrain", "periodic_retrain"]
STRAT_LABEL = {"static": "Static", "drift_monitor": "Drift monitor only", "drift_recalibrate": "Drift → recalibrate",
               "drift_retrain": "Drift → retrain", "periodic_retrain": "Periodic retrain",
               "rf_static": "RF static", "rf_adaptive": "RF adaptive"}


def _style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.facecolor": "white",
    })


def _shade_failures(ax, failures, horizon_h):
    for _, f in failures.iterrows():
        ax.axvspan(f["start"] - pd.Timedelta(hours=horizon_h), f["start"], color=WARN_SHADE, alpha=0.18, lw=0)
        ax.axvspan(f["start"], f["end"], color=FAIL_SHADE, alpha=0.22, lw=0)


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, bbox_inches="tight")
    plt.close(fig)


def make_all_figures(cfg: dict) -> list[str]:
    _style()
    P = cfg["paths"]
    R, out = Path(P["results"]), Path(P["figures"])
    out.mkdir(parents=True, exist_ok=True)
    H = cfg["labels"]["warning_horizon_hours"]
    minute = pd.read_parquet(Path(P["processed"]) / "minute_data.parquet")
    failures = pd.DataFrame(cfg["failures"])
    failures["start"], failures["end"] = pd.to_datetime(failures["start"]), pd.to_datetime(failures["end"])
    static = pd.read_parquet(R / "static_scores.parquet")
    meta = load_json(R / "anomaly_models.json")
    splits = load_json(R / "preprocessing_summary.json")["splits"]
    made = []

    # 1 sensor readings ------------------------------------------------------------
    sens = ["TP2", "Reservoirs", "Oil_temperature", "Motor_current", "DV_pressure"]
    hourly = minute[sens].resample("1h").mean()
    fig, axes = plt.subplots(len(sens), 1, figsize=(12, 9), sharex=True)
    for ax, s, col in zip(axes, sens, C):
        _shade_failures(ax, failures, H)
        ax.plot(hourly.index, hourly[s], color=col, lw=1)
        ax.set_ylabel(s, rotation=0, ha="right", va="center")
        for k in ("train", "val"):
            ax.axvline(pd.Timestamp(splits[k]["end"]), color=INK2, ls="--", lw=0.8)
    axes[0].set_title("1 · Sensor readings over time (hourly mean) — red = reported failure, amber = 2 h warning window, dashed = split boundaries")
    _save(fig, out, "01_sensor_readings.png"); made.append("01")

    # 2 normal vs abnormal ---------------------------------------------------------
    fig, axes = plt.subplots(1, len(sens), figsize=(14, 3.2))
    for ax, s in zip(axes, sens):
        normal = minute.loc[minute["y_warn"] == 0, s]
        warn = minute.loc[minute["y_warn"] == 1, s]
        lo, hi = np.nanpercentile(minute[s], [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        ax.hist(normal.clip(lo, hi), bins=bins, density=True, color=C[0], alpha=0.6, label="Normal operation")
        ax.hist(warn.clip(lo, hi), bins=bins, density=True, color=C[1], alpha=0.6, label="Warning + failure windows")
        ax.set_title(s, fontsize=9)
        ax.set_yticks([])
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("2 · Normal vs. pre-failure/failure minutes (density, all data)", fontweight="bold")
    _save(fig, out, "02_normal_vs_abnormal.png"); made.append("02")

    # 3 anomaly score distribution -------------------------------------------------
    fig, axes = plt.subplots(1, len(meta), figsize=(4.5 * len(meta), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, meta.items()):
        s = static[f"{name}_score"]
        y = minute["y_warn"].reindex(static.index)
        ls = np.log10(s.clip(lower=1e-9)) if name != "isolation_forest" else s
        bins = np.linspace(np.nanpercentile(ls, 0.5), np.nanpercentile(ls, 99.9), 60)
        ax.hist(ls[y == 0].dropna(), bins=bins, density=True, color=C[0], alpha=0.6, label="Normal")
        ax.hist(ls[y == 1].dropna(), bins=bins, density=True, color=C[1], alpha=0.6, label="Warning/failure")
        t = m["threshold"] if name == "isolation_forest" else np.log10(m["threshold"])
        ax.axvline(t, color=INK, lw=1.2, ls="--", label="Alarm threshold")
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("score" if name == "isolation_forest" else "log10(reconstruction error)")
        ax.set_yticks([])
    axes[0].legend(fontsize=7)
    fig.suptitle("3 · Anomaly score distributions (threshold = 99.5th pct of normal training scores)", fontweight="bold")
    _save(fig, out, "03_anomaly_score_distribution.png"); made.append("03")

    # 4 AE reconstruction error ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 3.6))
    _shade_failures(ax, failures, H)
    ae = static["autoencoder_score"].resample("10min").max()
    ax.plot(ae.index, ae, color=C[0], lw=0.7)
    ax.axhline(meta["autoencoder"]["threshold"], color=INK, ls="--", lw=1, label="threshold")
    ax.set_yscale("log")
    ax.set_title("4 · Autoencoder reconstruction error over time (10-min max, log scale)")
    ax.legend(loc="upper left")
    _save(fig, out, "04_autoencoder_reconstruction_error.png"); made.append("04")

    # 5-7 drift ----------------------------------------------------------------------
    sig = pd.read_parquet(R / "drift_signals.parquet")
    dev = pd.read_csv(R / "drift_events_offline.csv", parse_dates=["timestamp"])
    fig, ax = plt.subplots(figsize=(12, 3.8))
    _shade_failures(ax, failures, H)
    signals = list(sig.columns)
    for det, col, mk in (("ADWIN", C[0], "o"), ("PageHinkley", C[1], "D")):
        d = dev[dev["detector"] == det]
        ax.scatter(d["timestamp"], d["signal"].map(signals.index) + (0.15 if det == "ADWIN" else -0.15),
                   color=col, marker=mk, s=22, label=det, zorder=3)
    ax.set_yticks(range(len(signals)), signals)
    ax.set_title("5 · Data-drift monitoring timeline (detections per monitored signal; not proof of concept drift)")
    ax.legend(loc="upper left", ncol=2)
    _save(fig, out, "05_drift_timeline.png"); made.append("05")

    for num, det, col in (("06", "ADWIN", C[0]), ("07", "PageHinkley", C[1])):
        show = ["Oil_temperature", "Motor_current", "model_score"]
        fig, axes = plt.subplots(len(show), 1, figsize=(12, 6.5), sharex=True)
        for ax, s in zip(axes, show):
            _shade_failures(ax, failures, H)
            ax.plot(sig.index, sig[s], color=INK2, lw=0.7)
            for ts in dev[(dev["detector"] == det) & (dev["signal"] == s)]["timestamp"]:
                ax.axvline(ts, color=col, lw=1.2)
            ax.set_ylabel(f"{s}\n(z, hourly)", rotation=0, ha="right", va="center", fontsize=8)
        axes[0].set_title(f"{int(num)} · {det} detections (vertical lines) on standardised hourly signals")
        _save(fig, out, f"{num}_{det.lower()}_results.png"); made.append(num)

    # 8 model comparison -------------------------------------------------------------
    sm = pd.read_csv(R / "static_model_metrics.csv")
    ac = pd.read_csv(R / "adaptive_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    t = sm[sm["split"] == "test"].set_index("model")
    metrics = ["precision", "recall", "f1", "pr_auc"]
    x = np.arange(len(t))
    for i, m in enumerate(metrics):
        axes[0].bar(x + (i - 1.5) * 0.2, t[m].fillna(0), 0.18, color=C[i], label=m)
    axes[0].set_xticks(x, [s.replace("_", "\n") for s in t.index], fontsize=8)
    axes[0].set_title("Static models — test period (point-wise, target = y_warn)")
    axes[0].legend(ncol=4, fontsize=7)
    a = ac[ac["split"] == "stream"].copy()
    a["label"] = a["base_model"].str.replace("_", " ").str.replace("isolation forest", "IF").str.replace(
        "autoencoder", "AE").str.replace("random forest", "RF") + "\n" + a["strategy"].map(STRAT_LABEL)
    x = np.arange(len(a))
    for i, m in enumerate(metrics):
        axes[1].bar(x + (i - 1.5) * 0.2, a[m].fillna(0), 0.18, color=C[i])
    axes[1].set_xticks(x, a["label"], fontsize=6.5, rotation=60, ha="right")
    axes[1].set_title("Static vs. adaptive strategies — stream period (val + test)")
    fig.suptitle("8 · Model performance comparison (all values from results/*.csv)", fontweight="bold")
    _save(fig, out, "08_model_comparison.png"); made.append("08")

    # 9 confusion matrices -----------------------------------------------------------
    rows = a.reset_index(drop=True)
    n = len(rows)
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(13, 3.1 * np.ceil(n / ncol)))
    for ax, (_, r) in zip(axes.flat, rows.iterrows()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(np.log1p(cm), cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=9,
                    color="white" if np.log1p(v) > np.log1p(cm).max() * 0.6 else INK)
        ax.set_xticks([0, 1], ["no alarm", "alarm"]); ax.set_yticks([0, 1], ["normal", "warn/fail"])
        ax.set_title(r["label"].replace("\n", " · "), fontsize=8); ax.grid(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("9 · Confusion matrices — stream period (minutes)", fontweight="bold")
    _save(fig, out, "09_confusion_matrices.png"); made.append("09")

    # 10 SHAP importance -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, f, title, col in ((axes[0], "shap_rf_importance.csv", "Random Forest (early-warning class)", C[0]),
                              (axes[1], "shap_if_importance.csv", "Isolation Forest (anomaly score)", C[2])):
        d = pd.read_csv(R / f).head(15)[::-1]
        ax.barh(d["feature"], d["mean_abs_shap"], color=col)
        ax.set_title(title); ax.set_xlabel("mean |SHAP value|"); ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("10 · SHAP global feature importance (top 15)", fontweight="bold")
    _save(fig, out, "10_shap_importance.png"); made.append("10")

    # 11 performance before/after drift ---------------------------------------------
    wk = pd.read_csv(R / "weekly_metrics.csv", parse_dates=["week"])
    if "minutes" in wk:  # partial weeks (e.g. the final 4 hours of data) give meaningless rates
        wk = wk[wk["minutes"] >= 1440]
    prim = cfg["adaptive"]["primary_model"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for i, s in enumerate(["static", "drift_recalibrate", "drift_retrain", "periodic_retrain"]):
        d = wk[wk["model"] == f"{prim}|{s}"]
        axes[0].plot(d["week"], d["false_alarm_rate"] * 100, marker="o", ms=4, lw=1.6, color=C[i], label=STRAT_LABEL[s])
        axes[1].plot(d["week"], d["alarm_rate"] * 100, marker="o", ms=4, lw=1.6, color=C[i])
    log_ = load_json(R / f"adapt_log_{prim}_drift_retrain.json")
    for e in log_:
        if e["type"] == "retrain":
            for ax in axes:
                ax.axvline(pd.Timestamp(e["timestamp"]), color=C[2], ls=":", lw=1)
    for ax in axes:
        _shade_failures(ax, failures[failures["start"] > pd.Timestamp(splits["train"]["end"])], H)
    axes[0].set_ylabel("false alarm rate (%)"); axes[1].set_ylabel("share of minutes alarmed (%)")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title(f"11 · Weekly performance of {prim.replace('_', ' ')} strategies (dotted = drift-triggered retrains)")
    _save(fig, out, "11_performance_before_after_drift.png"); made.append("11")

    # 12 failure warning timeline ---------------------------------------------------
    ss = pd.read_parquet(R / "stream_scores.parquet")
    keys = [c[:-6] for c in ss.columns if c.endswith("|alarm")]
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(keys) + 1.5))
    _shade_failures(ax, failures[failures["end"] > ss.index[0]], H)
    for i, k in enumerate(keys):
        al = ss[f"{k}|alarm"].astype(bool)
        t = ss.index[al.values]
        ax.scatter(t, np.full(len(t), i), marker="|", s=40, color=C[i % 8], lw=0.6)
    ax.set_yticks(range(len(keys)), [k.replace("isolation_forest", "IF").replace("autoencoder", "AE")
                                     .replace("random_forest", "RF") for k in keys], fontsize=7)
    ax.set_title("12 · Failure warning timeline — alarm minutes per strategy (stream period)")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "12_failure_warning_timeline.png"); made.append("12")
    return made
