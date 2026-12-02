"""Unit tests. The tiny synthetic frames below are TEST FIXTURES ONLY — they exercise the
code paths and are never used to produce any reported result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data_processing as dp  # noqa: E402
from src.anomaly_detection import (AutoencoderDetector, IsolationForestDetector, LSTMAutoencoderDetector,  # noqa: E402
                                   alarms_from_scores, threshold_from_normal)
from src.drift_detection import StreamingDriftMonitor, run_detectors  # noqa: E402
from src.evaluation import alarm_episodes, event_metrics, pointwise_metrics  # noqa: E402
from src.feature_engineering import FeatureScaler, build_features, make_sequences  # noqa: E402
from src.utils import load_config  # noqa: E402

CFG = load_config()
A = ["TP2", "Oil_temperature"]
D = ["COMP"]


def fixture_raw(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2020-01-01", periods=n, freq="10s")
    df = pd.DataFrame({"timestamp": ts, "TP2": rng.normal(8, 0.5, n), "Oil_temperature": rng.normal(60, 2, n),
                       "COMP": rng.integers(0, 2, n).astype(float)})
    df = pd.concat([df, df.iloc[[5]]])  # duplicate row
    return df.sample(frac=1, random_state=1)  # shuffled order


def test_clean_resample_sorts_dedups_and_bins():
    m, st = dp.clean_and_resample(fixture_raw(), A, D, rule="1min")
    assert st["rows_after_dedup"] == 600
    assert m.index.is_monotonic_increasing
    assert len(m) == 100
    assert m["COMP"].between(0, 1).all()


def test_long_gaps_are_not_invented():
    raw = fixture_raw()
    raw = raw[(raw.timestamp < "2020-01-01 00:20") | (raw.timestamp > "2020-01-01 00:40")]
    m, st = dp.clean_and_resample(raw, A, D, rule="1min", max_ffill=5)
    assert st["bins_dropped_long_gaps"] > 0
    assert m.loc["2020-01-01 00:27":"2020-01-01 00:34"].empty


def test_labels_and_warning_window():
    idx = pd.date_range("2020-01-01", periods=600, freq="1min")
    df = pd.DataFrame({"x": 0.0}, index=idx)
    f = pd.DataFrame([{"id": 1, "start": idx[300], "end": idx[360]}])
    out = dp.add_labels(df, f, horizon_hours=1)
    assert out["y_fail"].sum() == 61
    assert out["y_prefail"].sum() == 60
    assert out["y_warn"].sum() == 121
    assert out.loc[idx[239], "y_warn"] == 0 and out.loc[idx[240], "y_warn"] == 1


def test_chronological_split_has_no_overlap():
    idx = pd.date_range("2020-01-01", periods=10, freq="1D")
    s = dp.chronological_split(pd.DataFrame(index=idx), "2020-01-04", "2020-01-07")
    assert list(s) == ["train"] * 3 + ["val"] * 3 + ["test"] * 4


def test_features_are_causal():
    """Changing a future value must not change any feature at an earlier time."""
    m, _ = dp.clean_and_resample(fixture_raw(), A, D)
    f1 = build_features(m, A, D, [10], ["mean", "std"], ["TP2"])
    m2 = m.copy()
    m2.iloc[80:, m2.columns.get_loc("TP2")] += 100
    f2 = build_features(m2, A, D, [10], ["mean", "std"], ["TP2"])
    pd.testing.assert_frame_equal(f1.iloc[:80], f2.iloc[:80])


def test_scaler_fit_on_train_only():
    X = pd.DataFrame({"a": np.r_[np.zeros(50), np.ones(50) * 10]})
    sc = FeatureScaler().fit(X.iloc[:50])
    # train std is 0 -> unit scale; test rows must sit far from the TRAIN mean (0), not at 0
    assert sc.transform(X.iloc[50:]).mean() == pytest.approx(10)


def test_sequences_do_not_cross_gaps():
    idx = pd.date_range("2020-01-01", periods=20, freq="1min").delete(range(8, 11))
    Z = np.arange(len(idx), dtype=float)[:, None]
    seqs, ends = make_sequences(Z, idx, seq_len=5)
    for s in seqs:
        assert np.all(np.diff(s[:, 0]) == 1)


@pytest.mark.parametrize("Det", [IsolationForestDetector, AutoencoderDetector])
def test_detectors_rank_outliers_higher(Det):
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 5)).astype("float32")
    kw = {"epochs": 5} if Det is AutoencoderDetector else {"n_estimators": 50, "max_samples": 256}
    det = Det(**kw).fit(Z)
    s_norm = det.score(Z[:200])
    s_out = det.score(Z[:200] + 6)
    assert s_out.mean() > s_norm.mean()


def test_lstm_autoencoder_runs_and_serialises(tmp_path):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=400, freq="1min")
    Z = rng.normal(size=(400, 3)).astype("float32")
    det = LSTMAutoencoderDetector(seq_len=10, stride=2, hidden=8, epochs=1).fit(Z, idx)
    s = det.score(Z, idx)
    assert np.isnan(s[:9]).all() and np.isfinite(s[9:]).all()
    det.save(tmp_path / "l.joblib")
    det2 = LSTMAutoencoderDetector.load(tmp_path / "l.joblib")
    np.testing.assert_allclose(det2.score(Z, idx)[9:], s[9:], rtol=1e-5)


def test_persistence_filter_suppresses_single_spikes():
    idx = pd.date_range("2020-01-01", periods=60, freq="1min")
    s = np.zeros(60)
    s[10] = 5           # single spike
    s[30:45] = 5        # sustained
    al = alarms_from_scores(s, idx, 1.0, persistence_minutes=5, fraction=0.6)
    assert al[10:15].sum() == 0
    assert al[35:45].all()


def test_persistence_requires_a_full_valid_window():
    idx = pd.date_range("2020-01-01", periods=8, freq="1min")
    al = alarms_from_scores(np.ones(8), idx, 0.5, persistence_minutes=15, fraction=0.6)
    assert not al.any()


def test_threshold_quantile():
    assert threshold_from_normal(np.arange(1001, dtype=float), 0.99) == pytest.approx(990)


def test_drift_detectors_fire_on_mean_shift():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=600, freq="1h")
    x = np.r_[rng.normal(0, 1, 300), rng.normal(4, 1, 300)]
    ev = run_detectors(pd.DataFrame({"s": x}, index=idx), CFG)
    assert set(ev["detector"]) == {"ADWIN", "PageHinkley"}
    assert (ev["timestamp"] >= idx[300]).any()
    mon = StreamingDriftMonitor(CFG, ["s"])
    fired = [mon.update({"s": v}) for v in x]
    assert any(fired[300:])


def test_metrics():
    y = np.array([0, 0, 1, 1, 0])
    a = np.array([0, 1, 1, 0, 0])
    m = pointwise_metrics(y, a, np.array([0.1, 0.6, 0.9, 0.4, 0.2]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["false_alarm_rate"] == pytest.approx(1 / 3)


def test_event_metrics_lead_and_delay():
    idx = pd.date_range("2020-01-01", periods=600, freq="1min")
    f = pd.DataFrame([{"id": 1, "start": idx[300], "end": idx[350]}, {"id": 2, "start": idx[500], "end": idx[550]}])
    al = np.zeros(600, int)
    al[280:290] = 1   # 20 min early for failure 1
    al[520:530] = 1   # 20 min late for failure 2
    al[50:60] = 1     # false alarm
    ev, s = event_metrics(idx, al, f, horizon_hours=1)
    assert ev.loc[0, "lead_time_min"] == 20 and ev.loc[1, "delay_min"] == 20
    assert ev.loc[0, "early_warned"] and not ev.loc[0, "failure_detected"]
    assert not ev.loc[1, "early_warned"] and ev.loc[1, "failure_detected"]
    assert s["early_warning_recall"] == pytest.approx(0.5)
    assert s["failure_detection_recall"] == pytest.approx(0.5)
    assert s["false_alarm_episodes"] == 1
    assert len(alarm_episodes(idx, al)) == 3


def test_event_metrics_does_not_credit_preexisting_alarm_as_warning():
    idx = pd.date_range("2020-01-01", periods=300, freq="1min")
    f = pd.DataFrame([{ "id": 1, "start": idx[180], "end": idx[200]}])
    al = np.zeros(300, int)
    al[100:185] = 1  # episode began before a 60-minute warning window
    ev, summary = event_metrics(idx, al, f, horizon_hours=1)
    assert not ev.loc[0, "early_warned"]
    assert not ev.loc[0, "failure_detected"]
    assert summary["combined_event_recall"] == 0
