"""Refresh report tables from saved Sonder experiment artifacts.

This does not retrain models or change alarms.  It recomputes evaluation summaries
from the historical scored stream, making pre-failure warnings and in-failure
detection explicit.  Use after a completed ``train.py`` run or with the shipped
artifacts: ``python scripts/refresh_evidence.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing import failure_table  # noqa: E402
from src.anomaly_detection import alarms_from_scores  # noqa: E402
from src.evaluation import classification_metrics, event_metrics  # noqa: E402
from src.utils import load_config  # noqa: E402


def _score_column(model: str, columns: pd.Index) -> str | None:
    for suffix in ("_prob", "_score", "|margin"):
        candidate = f"{model}{suffix}"
        if candidate in columns:
            return candidate
    return None


def _evaluate(scores: pd.DataFrame, truth: pd.DataFrame, model: str, alarm_col: str,
              split: str, cfg: dict, threshold: float | None = None) -> tuple[dict, list[dict]]:
    aligned = truth.reindex(scores.index)
    score_col = _score_column(model, scores.columns)
    score = scores[score_col].to_numpy() if score_col else None
    # Reapply the current full-window persistence rule to saved scores.  This
    # makes the evidence match the implementation even when an older artifact
    # was produced before that safety correction.
    if score is not None and threshold is not None:
        a = cfg["anomaly"]
        alarm = alarms_from_scores(score, scores.index, threshold, a["persistence_minutes"],
                                   a["persistence_fraction"]).astype(bool)
    else:
        alarm = scores[alarm_col].fillna(False).astype(bool).to_numpy()
    point = classification_metrics(aligned["y_warn"].to_numpy(), alarm, score)
    events, event_summary = event_metrics(scores.index, alarm, failure_table(cfg),
                                          cfg["labels"]["warning_horizon_hours"])
    events["model"], events["split"] = model, split
    return {"model": model, "split": split, **point, **event_summary}, events.to_dict("records")


def main() -> None:
    cfg = load_config(ROOT / "config/config.yaml")
    results = ROOT / cfg["paths"]["results"]
    out = results / "report_tables"
    out.mkdir(parents=True, exist_ok=True)
    truth = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "minute_data.parquet")
    # Older shipped processed artifacts predate the explicit column.  It is exactly
    # the combined historical target minus the failure-period label, so this is a
    # transparent backward-compatible derivation rather than a new label source.
    if "y_prefail" not in truth:
        truth["y_prefail"] = (truth["y_warn"].astype(bool) & ~truth["y_fail"].astype(bool)).astype(int)

    metric_rows, event_rows = [], []
    static = pd.read_parquet(results / "static_scores.parquet")
    anomaly_meta = __import__("json").loads((results / "anomaly_models.json").read_text())
    supervised_meta = __import__("json").loads((results / "supervised_models.json").read_text())
    for model in ("isolation_forest", "autoencoder", "lstm_autoencoder", "random_forest", "logistic_regression"):
        alarm_col = f"{model}_alarm"
        if alarm_col not in static:
            continue
        for split in ("val", "test"):
            mask = truth.reindex(static.index)["split"].eq(split)
            threshold = (anomaly_meta.get(model) or supervised_meta.get(model) or {}).get("threshold")
            row, events = _evaluate(static.loc[mask], truth, model, alarm_col, split, cfg, threshold)
            row["family"] = "supervised" if model in {"random_forest", "logistic_regression"} else "unsupervised"
            metric_rows.append(row); event_rows.extend(events)

    stream = pd.read_parquet(results / "stream_scores.parquet")
    stream_truth = truth.reindex(stream.index)
    for alarm_col in (c for c in stream if c.endswith("|alarm")):
        model = alarm_col[:-6]
        for split, mask in (("stream", pd.Series(True, index=stream.index)),
                            ("test", stream_truth["split"].eq("test"))):
            row, events = _evaluate(stream.loc[mask], truth, model, alarm_col, split, cfg, threshold=1.0)
            base, strategy = model.split("|", 1)
            row.update({"base_model": base, "strategy": strategy})
            metric_rows.append(row); event_rows.extend(events)

    metrics = pd.DataFrame(metric_rows)
    events = pd.DataFrame(event_rows)
    metrics.to_csv(out / "evaluation_metrics_explicit.csv", index=False)
    events.to_csv(out / "event_outcomes_explicit.csv", index=False)

    # An always-normal reference makes the effect of extreme class imbalance visible.
    baseline_rows = []
    for split in ("val", "test"):
        d = truth[truth["split"] == split]
        point = classification_metrics(d["y_warn"].to_numpy(), pd.Series(False, index=d.index).to_numpy())
        _, event_summary = event_metrics(d.index, pd.Series(False, index=d.index).to_numpy(), failure_table(cfg),
                                         cfg["labels"]["warning_horizon_hours"])
        baseline_rows.append({"model": "always_normal", "split": split, **point, **event_summary,
                              "target": "combined y_warn"})
    pd.DataFrame(baseline_rows).to_csv(out / "always_normal_baseline.csv", index=False)

    # Compact traceable tables for the written report.
    split_counts = truth.groupby("split").agg(
        minutes=("y_warn", "size"), prefailure_minutes=("y_prefail", "sum"),
        failure_minutes=("y_fail", "sum"), combined_positive_minutes=("y_warn", "sum"),
    ).reset_index()
    split_counts.to_csv(out / "partition_class_distribution.csv", index=False)
    print(f"Wrote evidence tables to {out}")


if __name__ == "__main__":
    main()
