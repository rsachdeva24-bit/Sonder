"""Unsupervised anomaly detectors and alarm logic.

All detectors follow one interface:
    fit(Z, index)   -> self      (Z = scaled features, assumed mostly normal)
    score(Z, index) -> np.ndarray (higher = more anomalous, one value per row)

IMPORTANT: an anomaly score is NOT a failure probability. Scores are only turned into
alarms through a threshold derived from the distribution of scores on normal training data.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .feature_engineering import make_sequences
from .utils import get_logger

log = get_logger("sonder.anomaly")


# =========================================================================== base
class BaseDetector:
    name = "base"
    supports_online_update = False  # documented honestly per detector

    def fit(self, Z: np.ndarray, index: pd.DatetimeIndex | None = None) -> "BaseDetector":
        raise NotImplementedError

    def score(self, Z: np.ndarray, index: pd.DatetimeIndex | None = None) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "BaseDetector":
        return joblib.load(path)


# =========================================================================== Isolation Forest
class IsolationForestDetector(BaseDetector):
    """Isolation Forest (Liu et al., 2008). Batch model: adaptation = refit on a new window."""

    name = "isolation_forest"

    def __init__(self, n_estimators=200, max_samples=4096, contamination="auto", seed=42):
        self.params = dict(n_estimators=n_estimators, max_samples=max_samples,
                           contamination=contamination, random_state=seed, n_jobs=-1)
        self.model: IsolationForest | None = None

    def fit(self, Z, index=None):
        self.model = IsolationForest(**self.params).fit(Z)
        return self

    def score(self, Z, index=None):
        return -self.model.score_samples(Z)  # sklearn: lower = more abnormal -> negate


# =========================================================================== Autoencoder (MLP)
def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


class AutoencoderDetector(BaseDetector):
    """Dense autoencoder; anomaly score = mean squared reconstruction error.

    Supports warm-start fine-tuning (`partial_fit`) on new data, which is cheaper than a
    full refit but still a mini-batch retrain, not true per-sample online learning.
    """

    name = "autoencoder"
    supports_online_update = True

    def __init__(self, hidden=(32, 8), epochs=15, batch_size=512, lr=1e-3, max_train_rows=120000, seed=42):
        self.hidden, self.epochs, self.batch_size, self.lr = list(hidden), epochs, batch_size, lr
        self.max_train_rows, self.seed = max_train_rows, seed
        self.net = None
        self.n_features = None
        self.history: list[float] = []

    def _build(self, f: int):
        torch, nn = _torch()
        dims = [f] + self.hidden
        enc, dec = [], []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        rdims = dims[::-1]
        for i, (a, b) in enumerate(zip(rdims[:-1], rdims[1:])):
            dec += [nn.Linear(a, b)] + ([nn.ReLU()] if i < len(rdims) - 2 else [])
        return nn.Sequential(*enc[:-1], nn.Tanh(), *dec)  # bounded bottleneck

    def _train(self, Z, epochs):
        torch, nn = _torch()
        rng = np.random.default_rng(self.seed)
        if len(Z) > self.max_train_rows:
            Z = Z[np.sort(rng.choice(len(Z), self.max_train_rows, replace=False))]
        X = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = nn.MSELoss()
        self.net.train()
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            tot = 0.0
            for i in range(0, len(X), self.batch_size):
                xb = X[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = lossf(self.net(xb), xb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            self.history.append(tot / len(X))
        self.net.eval()

    def fit(self, Z, index=None):
        torch, _ = _torch()
        torch.manual_seed(self.seed)
        self.n_features = Z.shape[1]
        self.net = self._build(self.n_features)
        self.history = []
        self._train(Z, self.epochs)
        return self

    def partial_fit(self, Z, epochs: int = 3):
        """Warm-start fine-tune on new (presumed normal) data."""
        self._train(Z, epochs)
        return self

    def reconstruction_errors(self, Z) -> np.ndarray:
        torch, _ = _torch()
        out = np.empty_like(Z, dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(Z), 65536):
                xb = torch.from_numpy(np.ascontiguousarray(Z[i:i + 65536], dtype=np.float32))
                out[i:i + 65536] = (self.net(xb) - xb).pow(2).numpy()
        return out

    def score(self, Z, index=None):
        return self.reconstruction_errors(Z).mean(axis=1)

    def __getstate__(self):  # make joblib-serialisable via state_dict
        st = self.__dict__.copy()
        if self.net is not None:
            st["_state_dict"] = {k: v.cpu() for k, v in self.net.state_dict().items()}
        st["net"] = None
        return st

    def __setstate__(self, st):
        sd = st.pop("_state_dict", None)
        self.__dict__.update(st)
        if sd is not None:
            self.net = self._build(self.n_features)
            self.net.load_state_dict(sd)
            self.net.eval()


# =========================================================================== LSTM autoencoder
class LSTMAutoencoderDetector(BaseDetector):
    """Sequence-to-sequence LSTM autoencoder over sliding windows of sensor readings.

    The score of a window is assigned to its last minute. Minutes without a complete
    gap-free window behind them receive NaN (they are excluded from evaluation of this model).
    """

    name = "lstm_autoencoder"

    def __init__(self, seq_len=30, stride=5, hidden=32, epochs=6, batch_size=256, lr=1e-3,
                 max_train_seqs=20000, seed=42):
        self.seq_len, self.stride, self.hidden = seq_len, stride, hidden
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.max_train_seqs, self.seed = max_train_seqs, seed
        self.net = None
        self.n_features = None
        self.history: list[float] = []

    def _build(self, f):
        torch, nn = _torch()

        class Net(nn.Module):
            def __init__(s, f, h):
                super().__init__()
                s.enc = nn.LSTM(f, h, batch_first=True)
                s.dec = nn.LSTM(h, h, batch_first=True)
                s.out = nn.Linear(h, f)

            def forward(s, x):
                _, (h, _) = s.enc(x)
                z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
                y, _ = s.dec(z)
                return s.out(y)

        return Net(f, self.hidden)

    def fit(self, Z, index=None):
        torch, nn = _torch()
        torch.manual_seed(self.seed)
        seqs, _ = make_sequences(Z, index, self.seq_len, self.stride)
        rng = np.random.default_rng(self.seed)
        if len(seqs) > self.max_train_seqs:
            seqs = seqs[np.sort(rng.choice(len(seqs), self.max_train_seqs, replace=False))]
        if len(seqs) == 0:
            raise ValueError("No gap-free sequences available for LSTM training")
        self.n_features = Z.shape[1]
        self.net = self._build(self.n_features)
        X = torch.from_numpy(seqs)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = nn.MSELoss()
        self.net.train()
        for ep in range(self.epochs):
            perm = torch.randperm(len(X))
            tot = 0.0
            for i in range(0, len(X), self.batch_size):
                xb = X[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = lossf(self.net(xb), xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(xb)
            self.history.append(tot / len(X))
            log.info("LSTM-AE epoch %d/%d loss=%.5f", ep + 1, self.epochs, self.history[-1])
        self.net.eval()
        return self

    def score(self, Z, index=None):
        torch, _ = _torch()
        scores = np.full(len(Z), np.nan, dtype=np.float32)
        # Score every minute (stride 1) in chunks to bound memory.
        chunk = 200_000
        for start in range(0, len(Z), chunk):
            lo = max(0, start - self.seq_len + 1)
            hi = min(len(Z), start + chunk)
            seqs, ends = make_sequences(Z[lo:hi], index[lo:hi], self.seq_len, 1)
            ends = ends + lo
            keep = ends >= start
            seqs, ends = seqs[keep], ends[keep]
            with torch.no_grad():
                for i in range(0, len(seqs), 4096):
                    xb = torch.from_numpy(seqs[i:i + 4096])
                    err = (self.net(xb) - xb).pow(2).mean(dim=(1, 2)).numpy()
                    scores[ends[i:i + 4096]] = err
        return scores

    __getstate__ = AutoencoderDetector.__getstate__
    __setstate__ = AutoencoderDetector.__setstate__


# =========================================================================== alarms
def threshold_from_normal(scores: np.ndarray, q: float) -> float:
    s = scores[np.isfinite(scores)]
    return float(np.quantile(s, q))


def alarms_from_scores(
    scores: np.ndarray,
    index: pd.DatetimeIndex,
    threshold: float | np.ndarray,
    persistence_minutes: int,
    fraction: float,
) -> np.ndarray:
    """Persistence filter with a full-valid-window requirement.

    An alarm at ``t`` needs at least ``persistence_minutes`` observed one-minute
    scores in the trailing window as well as the requested exceedance fraction.
    This prevents a short or gap-truncated sequence from satisfying persistence.
    """
    above = pd.Series((np.nan_to_num(scores, nan=-np.inf) > threshold).astype(float), index=index)
    frac = above.rolling(f"{persistence_minutes}min", min_periods=persistence_minutes).mean().values
    return (frac >= fraction).astype(np.int8)


def build_detector(name: str, cfg: dict, seed: int = 42) -> BaseDetector:
    a = cfg["anomaly"]
    if name == "isolation_forest":
        return IsolationForestDetector(seed=seed, **a["isolation_forest"])
    if name == "autoencoder":
        return AutoencoderDetector(seed=seed, **a["autoencoder"])
    if name == "lstm_autoencoder":
        return LSTMAutoencoderDetector(seed=seed, **a["lstm"])
    raise ValueError(name)


def timed_fit(det: BaseDetector, Z, index=None) -> float:
    t0 = time.perf_counter()
    det.fit(Z, index)
    return time.perf_counter() - t0
