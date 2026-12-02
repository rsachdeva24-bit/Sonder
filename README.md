# Sonder

**An adaptive machine-learning framework for early failure detection under changing operating conditions**

Sonder detects early signs of failure in a metro train's air production unit (MetroPT-3 dataset),
monitors data/covariate drift away from the model's training distribution, and adapts
when the drift is confirmed, and explains every alarm. Its research question is whether that
adaptation actually helps compared with a model trained once. The answer is reported honestly in
`docs/REPORT_EVIDENCE.md` and the dashboard's *Research Results* page.

Sonder does **not** claim to prove concept drift: ADWIN, Page-Hinkley, and KS monitor changes in
sensor distributions and anomaly-score behaviour. Sparse maintenance labels are insufficient to establish
a change in the input-to-failure relationship.

Everything runs on a normal laptop CPU. The full pipeline takes about 15 minutes on 2 cores.

---

## 1. Installation

Requires Python 3.10 or newer.

```bash
cd /path/to/Sonder_Submission
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only build
pip install -r requirements.txt
```

## 2. Dataset

The project ships with the processed data, trained models and results, so **the dashboard works
immediately**. To retrain from scratch you need the raw CSV:

1. Download MetroPT-3 from <https://archive.ics.uci.edu/dataset/791/metropt+3> (~208 MB).
2. Put `MetroPT3(AirCompressor).csv` in `data/raw/`.

`train.py` tries to download it automatically and prints these instructions if that fails.

The CSV is **unlabeled**. Failure labels come from the four maintenance reports published on the
UCI page (all air leaks, April–July 2020), stored in `config/config.yaml`.

## 3. Running

| What | Command |
|---|---|
| Dashboard | `streamlit run dashboard/Overview.py` (opens http://localhost:8501) |
| Full training + experiments | `python train.py` (add `--skip-lstm` for a faster run) |
| Refresh report evidence from saved artifacts | `python scripts/refresh_evidence.py` |
| Score new raw readings | `python run.py infer --csv path/to/readings.csv` |
| Unit tests | `python -m pytest -q tests` |

`run.py train`, `run.py dashboard` and `run.py test` are shortcuts for the same commands.

### Putting the dashboard online (optional, free)

1. Push this folder to a GitHub repository. Leave out `data/raw/`; the dashboard does not need it.
2. Go to <https://share.streamlit.io>, choose **New app**, and pick the repo with main file `dashboard/Overview.py`.
3. If a single file exceeds GitHub's 100 MB limit, use Git LFS for `data/processed/*.parquet`.

## 4. Project structure

```
Sonder/
├── config/config.yaml          all parameters (fixed before looking at results)
├── data/raw/                   MetroPT-3 CSV (not shipped; see §2)
├── data/processed/             1-min sensor data + engineered features (parquet)
├── models/                     saved scaler, detectors and classifiers (joblib)
├── src/
│   ├── data_processing.py      ingestion, inspection, cleaning, labels, chronological split
│   ├── feature_engineering.py  causal rolling features, scaler, gap-aware sliding windows
│   ├── anomaly_detection.py    Isolation Forest, Autoencoder, LSTM Autoencoder, alarm logic
│   ├── failure_prediction.py   Random Forest, Logistic Regression, calibration, thresholds
│   ├── drift_detection.py      ADWIN, Page-Hinkley (River), KS comparison
│   ├── adaptive_learning.py    prequential stream simulator and adaptation strategies
│   ├── explainability.py       SHAP, reconstruction-error attribution, z-deviation
│   ├── evaluation.py           point-wise, event-wise and weekly metrics
│   ├── visualization.py        the 12 report figures
│   └── findings.py             findings text generated from the result files
├── dashboard/Overview.py + pages/   7-page Streamlit dashboard
├── results/                    metrics CSVs, logs, explanations, figures/
├── reports/                    project report and literature review
├── tests/                      unit tests
├── train.py                    training and experiment pipeline
└── run.py                      CLI: train / dashboard / infer / test
```

## 5. Method in brief

- **Preprocessing.** The 10 s data is aggregated into 1-minute bins. Gaps of 5 minutes or less are forward-filled; longer gaps (up to 48 h) are dropped, not imputed.
- **Features.** 83 features built from trailing (causal) 10- and 60-minute rolling statistics, digital duty cycles and differences.
- **Targets.** `y_prefail` marks the strictly pre-failure 2-hour window; `y_fail` marks the reported
  interval; `y_warn` is their combined historical warning/detection target. Report tables score early
  warning and failure-period detection separately.
- **Split.** Chronological:
  - train: Feb 1 – May 14 (failure #1)
  - validation: May 15 – Jun 14 (failures #2, #3)
  - test: Jun 15 – Sep 1 (failure #4)
- **Leakage controls.** The scaler is fitted on training rows only. Features never use future data (this is unit-tested). There is no random splitting anywhere.
- **Models.**
  - Unsupervised detectors (Isolation Forest, Autoencoder, LSTM Autoencoder) are trained on normal training minutes. Their alarm threshold is the 99.5th percentile of training scores, plus a 15-minute persistence filter.
  - Supervised classifiers (Random Forest, Logistic Regression) use class-balanced weights and are Platt-calibrated on the validation period.
- **Drift detection.** ADWIN and Page-Hinkley run on hourly standardised sensor means and on the model's mean anomaly score.
- **Adaptation**, run as an hour-by-hour stream with a 24 h label delay. Strategies compared:
  - static
  - drift monitor only
  - drift → recalibrate threshold
  - drift → retrain
  - periodic retrain
  - for the Random Forest: label-delayed retraining

  An update is triggered only when 2 or more signals drift in the same hour, with a 7-day cooldown between updates.

### What is online and what is not

| Component | Update style |
|---|---|
| ADWIN, Page-Hinkley | genuinely online, one observation at a time |
| Isolation Forest, Random Forest, Logistic Regression | batch; adaptation means refitting on a sliding window |
| Autoencoder | batch refit; also supports warm-start fine-tuning (`partial_fit`) |
| LSTM Autoencoder | batch, trained once; not used in the adaptation loop (too slow to retrain hourly on CPU) |

## 6. Honesty rules followed

- No simulated failures and no hardcoded metrics: every number and graph is computed from the result files.
- Anomaly scores are never presented as probabilities. Only the Random Forest output is calibrated, and the dashboard says so.
- A drift alarm is shown as a model-reliability signal, never as a failure prediction.
- Limitations and negative results are reported (see the report, §11).
