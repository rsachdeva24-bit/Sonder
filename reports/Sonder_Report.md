# Sonder: An Adaptive Machine Learning Framework for Early Failure Detection Under Changing Operating Conditions

*Project report. Every number in this report was produced by `python train.py` on the real MetroPT-3 dataset. The run took 9.7 minutes on a 2-core CPU and the raw outputs are in `results/`. Figures are in `results/figures/`.*

---

## Abstract

Predictive-maintenance models are usually trained once on historical sensor data, yet the
operating conditions of industrial equipment change over time. We study whether adding
concept-drift detection and drift-triggered adaptation to anomaly-based failure detection
improves early warning on a real asset: the air production unit of a Porto metro train (MetroPT-3,
1.52 million readings, February–August 2020, four reported air-leak failures).

We compare five detectors (Isolation Forest, dense Autoencoder, LSTM Autoencoder, Random Forest,
Logistic Regression) under a strict chronological protocol. ADWIN and Page-Hinkley detectors
monitor the data stream. We replay the validation and test months hour by hour, with a 24-hour label
delay, and compare five strategies:

- static model
- drift monitoring only
- drift-triggered threshold recalibration
- drift-triggered retraining
- blind periodic retraining

Main results:

- Sensor behaviour is clearly non-stationary: 173 drift detections over seven months.
- Drift detection alone changes nothing about accuracy, by construction.
- Whether adaptation helps depends on the model. For the Autoencoder, threshold recalibration
  cut false-alarm episodes from 2.01 to 0.65 per day and raised test F1 from 0.037 to 0.226.
  Drift-triggered *retraining* of the same model made it much worse.
- For Isolation Forest, gains were marginal (stream F1 0.048 → 0.053).
- For the supervised Random Forest, adaptation did not help at all.
- One important finding: every adaptive strategy fired an update *during* failure #3, because a failure is itself a
  distribution shift. That is the central hazard of drift-triggered adaptation in maintenance.

With only three failures in the evaluation stream, these are tendencies rather than
statistically established effects.

## 1. Introduction

Unplanned failures of rolling-stock components cause service disruption and costly corrective
maintenance. Data-driven predictive maintenance (PdM) aims to flag degradation early enough to
intervene [9]. Most PdM pipelines assume that the data seen in operation resembles the training
data. In practice, seasons, duty cycles, routes and component wear change the sensor
distributions, which is known as *concept drift* [1, 2]. A detector calibrated on winter data may raise
spurious alarms, or miss real ones, in summer.

Sonder is an end-to-end system that combines anomaly detection, failure prediction, drift
monitoring, adaptive learning and explainability. It is used here mainly as an **experimental
instrument** to measure whether adaptation is worth its cost and risk.

## 2. Problem statement

Given a multivariate sensor stream from a compressor and a small set of maintenance reports,
we want to:

1. raise alarms before or early in a reported failure;
2. detect when sensor behaviour changes;
3. detect when the deployed model may no longer be reliable;
4. decide whether adapting the model improves performance compared with a fixed model;
5. explain every alarm in terms of physical sensors.

All of this has to happen without random splitting, without leaking future information, and without
treating anomaly scores as probabilities or drift alarms as failures.

## 3. Literature review

The full review, with objective, method, limitations and relevance for each of 12 verified papers, is in
`reports/literature_review.md`. In summary:

- **Concept drift.** [1] and [2] categorise drift and adaptation strategies.
  - ADWIN [3] detects mean changes in a stream with adaptive windows.
  - Page's CUSUM [4] underlies the Page-Hinkley test.
  - River [12] provides streaming implementations of both.
- **Anomaly detection.**
  - Isolation Forest [5] isolates anomalies with random trees.
  - LSTM-based detectors with error thresholding have been used on industrial telemetry [6].
- **The asset.** Davari et al. [7] applied deep-learning anomaly detection to this type of metro
  air production unit. Veloso et al. [8] document the MetroPT data and its failure reports.
- **Explainability.** SHAP [10] and TreeSHAP [11] give additive attributions for tree models.

## 4. Research gap

The building blocks are well established, and their combination is described in surveys [1, 2],
so **we do not claim the combination is novel**. What we did not find for this asset is a
*controlled* comparison, on the same detectors and the same failures, of static, drift-monitored,
drift-recalibrated, drift-retrained and periodically retrained models. Such a comparison should run under
realistic label delay and report the cost of each update and an explanation for each alarm. The
gap-analysis table is in `reports/literature_review.md` §2. Our literature search was targeted, not
systematic.

## 5. Objectives

1. Build a reproducible, leakage-free preprocessing and feature pipeline for MetroPT-3.
2. Benchmark unsupervised and supervised detectors on the reported failures.
3. Characterise drift in the sensor stream with ADWIN, Page-Hinkley and KS tests.
4. Compare static and adaptive strategies prequentially, with label delay, reporting accuracy,
   false alarms, detection delay, lead time, update count and compute cost.
5. Explain alarms with SHAP, reconstruction-error attribution and z-score deviation.
6. Present everything in an interactive dashboard connected only to real outputs.

## 6. Proposed methodology

### 6.1 Data

MetroPT-3 (UCI, DOI 10.24432/C5VW3R).

- **Size:** 1,516,948 rows, sampled every 10 s, from 2020-02-01 00:00 to 2020-09-01 03:59.
- **Sensors (15):**
  - 7 analog: TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current
  - 8 digital: COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses
- **Quality:** no missing values or duplicate rows. 275 gaps longer than 5 minutes, 160 longer than 1 h; the longest is 48.0 h.

**Labels.** The CSV is unlabeled. The four failure reports on the UCI page are all air leaks with
"high stress" severity:

| # | Start | End |
|---|---|---|
| 1 | 2020-04-18 00:00 | 2020-04-18 23:59 |
| 2 | 2020-05-29 23:30 | 2020-05-30 06:00 |
| 3 | 2020-06-05 10:00 | 2020-06-07 14:30 |
| 4 | 2020-07-15 14:30 | 2020-07-15 19:00 |

No failures were simulated or invented.

### 6.2 Preprocessing

1. Parse timestamps, drop duplicates, and sort chronologically.
2. Aggregate into 1-minute bins. Analog signals use the mean; digital signals use the mean, which is the duty cycle.
3. Forward-fill gaps of 5 minutes or less.
   - 54,240 empty bins out of 306,960; 52,735 of them belong to long gaps and are **dropped, not imputed**.
   - This leaves 254,225 usable minutes.
4. Label minutes with `y_warn = 1` from 2 h before each reported failure start to its end. This is the
   early-warning target. `y_fail` marks the failure interval alone.
5. Split chronologically:

   | Split | Period | Minutes | Failures | Warning/failure minutes |
   |---|---|---|---|---|
   | Train | Feb 1 – May 14 | 123,479 | #1 | 1,560 |
   | Validation | May 15 – Jun 14 | 37,334 | #2, #3 | 3,509 |
   | Test | Jun 15 – Sep 1 | 93,412 | #4 | 391 |

### 6.3 Feature engineering

There are 83 features:

- the 15 raw 1-minute values
- trailing 10- and 60-minute mean, std, min and max of each analog sensor
- 60-minute duty cycles of the digital signals
- first differences of TP2, Reservoirs, Oil_temperature and Motor_current (set to 0 across gaps)

All windows are **trailing**, so a feature never uses future data. A unit test changes a future value and
asserts that earlier features are unchanged. The scaler is fitted on normal training minutes only. LSTM
sequences (30 minutes) never cross a data gap.

### 6.4 Models

| Model | Type | Training data | Decision rule |
|---|---|---|---|
| Isolation Forest [5] | unsupervised | normal train minutes | score > 99.5th pct of train scores |
| Dense Autoencoder (83→32→8→32→83) | unsupervised | normal train minutes (≤120k) | reconstruction MSE > 99.5th pct |
| LSTM Autoencoder (hidden 32, 30-min windows) | unsupervised | 20k train sequences | sequence MSE > 99.5th pct |
| Random Forest | supervised, `y_warn` | all train minutes, balanced subsample | Platt-calibrated P > F1-optimal threshold on validation |
| Logistic Regression | supervised, `y_warn` | same | same |

All alarms pass through a **persistence filter**: an alarm is raised only when at least 60% of the last 15
minutes exceed the threshold. This suppresses single-minute spikes.

**Class imbalance:** fewer than 2% of training minutes are positive. We keep every positive minute,
randomly subsample negatives, and use class-balanced weights.

### 6.5 Drift detection

River's ADWIN (δ = 0.002) and Page-Hinkley (two-sided, threshold 50, minimum 48 instances) run on six
hourly signals:

- the hourly means of TP2, Reservoirs, Oil_temperature, Motor_current and DV_pressure, each standardised with training statistics
- the deployed model's mean anomaly score, which serves as an unsupervised proxy for model error because labels arrive late

A KS test compares each 7-day window with the first 14 days.

### 6.6 Adaptive learning (prequential stream)

The validation and test months are replayed hour by hour. Every strategy starts from the same
model trained on the training split.

| Strategy | What changes |
|---|---|
| Static | nothing |
| Drift monitor only | logs drift alarms ("model may be unreliable"); predictions unchanged |
| Drift → recalibrate | re-estimates the alarm threshold from the last 14 days |
| Drift → retrain | refits scaler, model and threshold on the last 30 days of presumed-normal data |
| Periodic retrain | refits every 14 days regardless of drift (control) |
| RF adaptive | retrains the Random Forest on all labels released so far |

**When an update fires**

- Drift-triggered updates need drift on at least 2 signals in the same hour.
- There is a 7-day cooldown between updates, so the model is not retrained on every fluctuation.
- For the RF adaptive strategy, a newly released maintenance report also triggers an update and bypasses the cooldown.

**Data safeguards**

- **Label delay:** a failure's labels become known 24 h after it ends.
- Minutes in released failure windows are excluded from all adaptation data.
- Minutes above the current threshold are excluded from *model fitting* data.

**A bias we found and corrected.** In an earlier run we also excluded alarmed minutes from
*threshold* estimation. That truncates the upper tail of the scores, so every recalibration lowered the threshold:
Isolation Forest went 0.66 → 0.56 and the Autoencoder 1.61 → 0.54 over five updates. That ratchet produced a spurious
"improvement". All results below use the corrected procedure, where thresholds are estimated on all non-failure minutes.

**What is online and what is not:**

- ADWIN and Page-Hinkley are truly online.
- All model updates are event-triggered batch refits on a sliding window.
- The Autoencoder additionally supports warm-start fine-tuning, but we refit it for a like-for-like comparison.
- The LSTM is trained once; it is too slow to retrain inside the hourly loop on a CPU.

### 6.7 Evaluation

- **Point-wise metrics**, computed over every minute against `y_warn`: precision, recall, F1, false-alarm rate (FP / negatives), ROC-AUC and PR-AUC.
  - For adaptive runs, the AUCs use score ÷ current threshold, so model versions with different score scales are comparable.
- **Event-wise metrics:** a failure counts as detected if any alarm falls between 2 h before its start and its end.
  - Lead time and delay are measured from the *onset of the alarm episode* relative to the reported start.
- **False alarms:** alarm episodes (gaps of 30 minutes or less merged) that touch no warning window, reported per day.
- **Cost:** update count, seconds per update, and total wall time.

## 7. System architecture

```mermaid
flowchart LR
  A[1 Data ingestion<br/>UCI CSV] --> B[2 Preprocessing<br/>dedup, 1-min bins,<br/>labels, time split]
  B --> C[3 Feature engineering<br/>causal rolling stats,<br/>sliding windows]
  C --> D[4 Anomaly detection<br/>IF, AE, LSTM-AE]
  C --> E[5 Failure prediction<br/>RF, LogReg, calibrated]
  C --> F[6 Drift detection<br/>ADWIN, Page-Hinkley, KS]
  D --> F
  F --> G[7 Adaptive learning<br/>recalibrate / retrain<br/>cooldown + safe data]
  G --> D
  G --> E
  D --> H[8 Explainability<br/>SHAP, AE error, z-dev]
  E --> H
  D & E & G --> I[9 Evaluation]
  H & I & F --> J[10 Streamlit dashboard]
```

### Workflow

```mermaid
flowchart TD
  S[Raw 10 s readings] --> P[Clean + 1-min bins]
  P --> L[Attach report labels] --> T{Chronological split}
  T -->|train| FIT[Fit scaler + models<br/>thresholds from normal train]
  T -->|val + test| STREAM[Replay hour by hour]
  FIT --> STREAM
  STREAM --> SCORE[Score minute] --> ALARM[Persistence filter → alarm]
  STREAM --> MON[Update ADWIN / PH] --> TRIG{≥2 signals drift<br/>and cooldown passed?}
  TRIG -->|yes| ADAPT[Recalibrate or retrain<br/>on presumed-normal window]
  ADAPT --> STREAM
  TRIG -->|no| STREAM
  ALARM --> EXPL[Explain alarm] --> DASH[Dashboard + report]
  ALARM --> EVAL[Metrics] --> DASH
```

## 8. Implementation

The code is in Python and uses pandas, NumPy, scikit-learn, PyTorch (CPU), River, SHAP, Matplotlib, Plotly and
Streamlit. It is organised into one module per architectural block in `src/`.

- `train.py` runs phases 1–8.
- `run.py infer` scores new raw readings with the saved models, without refitting (a separate inference path).
- Models are serialised with joblib; the PyTorch models are saved as state dictionaries.
- All parameters live in `config/config.yaml` and were fixed before we looked at the results.
- Logging goes to `results/logs/`.
- There are 15 unit tests. They cover:
  - cleaning, gap handling, labels and the chronological split
  - feature causality and train-only scaling
  - gap-free sequences
  - detector behaviour and serialisation
  - the persistence filter
  - drift detectors on a known mean shift
  - metric definitions

## 9. Experimental setup

| Setting | Value |
|---|---|
| Hardware | 2-core CPU, 8 GB RAM, no GPU |
| Pipeline runtime | 9.7 minutes in total (static models 55 s, adaptive simulations 351 s, SHAP explanations about 170 s) |
| Seed | 42 |
| Training time per model | Isolation Forest 0.9 s; Autoencoder 5.9 s; LSTM-AE 7.0 s; Random Forest 13.9 s; Logistic Regression 1.3 s |

## 10. Results and discussion

### 10.1 The data drifts

![Sensor readings](../results/figures/01_sensor_readings.png)

TP2, Motor_current and Oil_temperature visibly change level at the end of February and again in
mid-May, outside any failure. KS distances of weekly windows against the first two weeks reach:

| Sensor | Max KS distance |
|---|---|
| Oil_temperature | 0.90 |
| DV_pressure | 0.82 |
| TP2 | 0.67 |
| Motor_current | 0.66 |
| Reservoirs | 0.31 |

Over the seven months, ADWIN fired 88 times and Page-Hinkley 85 times:

| Signal | ADWIN | Page-Hinkley |
|---|---|---|
| model_score | 20 | 26 |
| Oil_temperature | 19 | 15 |
| Motor_current | 16 | 12 |
| TP2 | 14 | 13 |
| DV_pressure | 11 | 12 |
| Reservoirs | 8 | 7 |

Most detections lie far from any failure (Fig. 5), which confirms that **drift ≠ failure**. The
frequent firing on cyclic signals is why we require agreement across signals plus a cooldown before
adapting.

![Drift timeline](../results/figures/05_drift_timeline.png)

### 10.2 Static models

**Test period** (Jun 15 – Sep 1, failure #4 only):

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Failure #4 | False-alarm episodes/day |
|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.056 | 0.120 | 0.076 | 0.977 | 0.100 | 183 min after start | 0.91 |
| Autoencoder | 0.019 | 0.468 | 0.037 | 0.868 | **0.224** | **59 min before start** | 2.47 |
| LSTM Autoencoder | 0.004 | 0.246 | 0.007 | 0.782 | 0.138 | 175 min after start | 0.41 |
| Random Forest | 0.000 | 0.000 | 0.000 | 0.896 | 0.033 | missed | 0.03 |
| Logistic Regression | 0.081 | 0.182 | 0.112 | 0.733 | 0.058 | 22 min after start | 0.04 |

![Comparison](../results/figures/08_model_comparison.png)

**Discussion**

- **Ranking vs. alarming.** The unsupervised detectors rank failure minutes well (ROC-AUC up to 0.98). But at a threshold fixed on
  training data they turn that into few correct alarm-minutes, so point-wise F1 stays low.
- **Early warning.** Only the static Autoencoder warned *before* the reported start of failure #4, by 59 minutes.
- **What the alarm showed.** At the peak of the Isolation Forest alarm during failure #4, the most deviant feature was the
  60-minute duty cycle of **LPS**, the low-pressure switch, which is active below 7 bar. It sat 45 standard deviations above normal.
  That is physically consistent with an air leak.
- **The supervised models overfit.** The Random Forest reached F1 0.567 on validation, where its threshold
  and calibration were chosen, and **0.000 on test**. Trained on a single failure, it does not
  generalise.
- **The LSTM Autoencoder was the noisiest detector.** Its false-alarm *rate* was 27.5% of test minutes.

### 10.3 Static vs. drift-aware vs. adaptive

**Stream period** (validation + test, failures #2–#4):

| Model | Strategy | F1 | PR-AUC | Failures hit | False alarms/day | Updates | s/update |
|---|---|---|---|---|---|---|---|
| Isolation Forest | Static | 0.048 | 0.234 | 2/3 | 0.89 | 0 | – |
| Isolation Forest | Drift monitor only | 0.048 | 0.234 | 2/3 | 0.89 | 0 | – |
| Isolation Forest | Drift → recalibrate | 0.022 | 0.186 | 1/3 | 0.83 | 5 | 0.15 |
| Isolation Forest | Drift → retrain | **0.053** | 0.132 | 2/3 | 0.86 | 4 | 1.2 |
| Isolation Forest | Periodic retrain | 0.036 | 0.132 | 2/3 | 0.84 | 7 | 1.2 |
| Autoencoder | Static | 0.044 | 0.068 | 2/3 | 2.01 | 0 | – |
| Autoencoder | Drift monitor only | 0.044 | 0.068 | 2/3 | 2.01 | 0 | – |
| Autoencoder | Drift → recalibrate | 0.077 | 0.062 | 2/3 | **0.65** | 4 | 0.02 |
| Autoencoder | Drift → retrain | 0.018 | 0.032 | 2/3 | 1.04 | 4 | 1.6 |
| Autoencoder | Periodic retrain | **0.079** | 0.080 | 2/3 | 0.71 | 7 | 1.6 |
| Random Forest | Static | **0.156** | 0.343 | 1/3 | 0.04 | 0 | – |
| Random Forest | Adaptive (label-delayed) | 0.152 | 0.248 | 1/3 | 0.00 | 6 | 34.9 |

**On the test slice only:**

- Autoencoder: drift → recalibrate reached F1 0.226, compared with 0.037 for static, at a false-alarm rate of 0.5% instead of 9.9%.
- Isolation Forest: drift → retrain reached F1 0.144 (recall 0.228), compared with 0.076 for static.

![Weekly performance](../results/figures/11_performance_before_after_drift.png)

**What the comparison shows**

1. **Drift detection alone does not improve accuracy.** It only flags when the model may be unreliable.
   The monitor-only rows are identical to static by design. Detection costs about 2.5 s over the
   whole 109-day stream.
2. **The benefit of adaptation depends on the model.**
   - **Autoencoder.** Its reconstruction-error scale drifts with operating conditions. Re-estimating
     only the threshold (0.02 s per update) cut false-alarm episodes by two-thirds, from 2.01 to 0.65 per day,
     while hitting the same failures. Fully *retraining* it made it worse: the false-alarm rate rose from 7.5% to 17.8%
     and ROC-AUC fell from 0.68 to 0.49.
   - **Isolation Forest.** Already fairly stable; retraining gave only a marginal improvement.
   - **Random Forest.** Adaptation did not help. After learning failures #2 and #3 it still missed failure #4,
     whose sensor signature differs.
3. **Drift-triggered vs. periodic updates.** Drift-triggered retraining needed 4 updates where periodic
   retraining used 7. It was better for Isolation Forest (F1 0.053 vs. 0.036) but worse for the Autoencoder
   (0.018 vs. 0.079). So drift triggering saves updates, but it does not guarantee better updates.
4. **Adaptation during failures is the main hazard.** All four unsupervised drift-adaptive runs updated
   on **2020-06-06 at 22:00**, and the RF adaptive run on 2020-06-07 at 08:00 — both *during* failure #3. They did so because the failure itself produced the
   strongest drift signal, with 5–6 signals at once. Its report was not yet released (24-hour label delay), so the
   update window could include faulty minutes. The thresholds of the retrained Autoencoder jumped after that update
   (from 4.97 to 18.2), which explains its poor performance afterwards. **A drift detector cannot tell a
   new normal from a developing fault**, and an adaptation policy must account for that, for example by
   holding updates while anomaly rates are elevated.
5. **Failure #2 was missed by every unsupervised strategy**, even though its window has complete data
   (511 of 511 minutes). Its 6.5-hour interval did not push any detector's score far enough above the
   threshold for long enough to pass the persistence filter. Only the supervised models (Random Forest and Logistic Regression) flagged it.
   Detections of failure #3 came about 34 hours after its reported start, part-way through a 52-hour failure.

![Warning timeline](../results/figures/12_failure_warning_timeline.png)

### 10.4 Explainability

![SHAP](../results/figures/10_shap_importance.png)

**What drives each model**

- **Random Forest.** SHAP attributes failure warnings mainly to pressure features: Reservoirs, TP3 and H1 60-minute maxima. Summed by sensor:

  | Sensor | Mean \|SHAP\| |
  |---|---|
  | TP3 | 0.148 |
  | Reservoirs | 0.117 |
  | H1 | 0.105 |

- **Isolation Forest.** Its anomaly scores are driven mostly by:
  - DV_pressure, the most important sensor overall
  - the Oil_level duty cycle
  - TP2

**Per-alarm explanations.** We explained the 52 longest alarm episodes; 7 of them overlap a reported failure. Each explanation reports:

- the largest z-score deviations
- Isolation Forest SHAP
- Autoencoder error shares
- the Random Forest's calibrated probability

**Two caveats**

- SHAP explains the *model*, not the physics.
- The Random Forest's probability is calibrated on the validation period. Its value at failure #4's peak was 5.2%, which illustrates how poorly it transfers.

## 11. Limitations

- **Few failures.** There are four failures, all air leaks; three are in the evaluation stream and one in test. Event-level
  results are anecdotal, and F1 differences of a few hundredths can flip with one alarm episode.
- **Report-based labels.** Labels are maintenance-report intervals. True onsets may differ, so lead times are relative to the reports.
- **Missing data near failures.** Long data gaps (up to 48 h) are dropped, and some pre-failure periods are missing.
- **Untuned parameters.** Drift and adaptation parameters were set a priori. Other settings would change how often updates fire.
- **Leakage into adaptation windows.** Unreleased failures can enter adaptation windows (§10.3, point 4).
- **External validity.** The study covers a single asset, a single failure mode and seven months.
- **No dynamic thresholding.** Thresholds are fixed quantiles; dynamic thresholding [6] was not explored.

## 12. Conclusion

On MetroPT-3:

- **Drift is pervasive.** Detecting it is cheap and useful as a reliability flag, but it does not improve detection by itself.
- **Adaptation can help.** The clearest case is threshold recalibration of a reconstruction-based detector, which cut false alarms by about two-thirds.
- **Adaptation can also hurt.** Full retraining degraded the Autoencoder, and supervised retraining did not generalise to an unseen failure.
- **Failures are themselves drift.** Drift-triggered adaptation therefore needs explicit protection against learning a developing fault as normal.

We therefore answer the research question with a qualified *sometimes*. Lightweight recalibration helps;
heavyweight retraining needs safeguards; and both should be validated on more failure events before
deployment.

## 13. Future scope

- **More data.** Evaluate on MetroPT-2 and other units with more failures, and report confidence intervals.
- **Safer adaptation.** Hold updates while anomaly rates are elevated, or require stable drift for N hours.
- **Better thresholds.** Use dynamic, non-parametric thresholding [6].
- **Incremental models.** Try models such as Half-Space Trees in River for genuine per-sample adaptation.
- **More context.** Add operating context (route, ambient temperature) and maintenance-log text.
- **Cost-aware alarms.** Use a cost-sensitive alarm policy that weighs missed failures against inspection effort.

## References

[1] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. A survey on concept drift adaptation. *ACM Computing Surveys* 46(4):1–37, 2014. doi:10.1145/2523813

[2] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, G. Zhang. Learning under Concept Drift: A Review. *IEEE Transactions on Knowledge and Data Engineering*, 2019. doi:10.1109/TKDE.2018.2876857

[3] A. Bifet, R. Gavaldà. Learning from Time-Changing Data with Adaptive Windowing. *Proc. SIAM International Conference on Data Mining*, 2007. doi:10.1137/1.9781611972771.42

[4] E. S. Page. Continuous Inspection Schemes. *Biometrika* 41(1–2):100–115, 1954. doi:10.1093/biomet/41.1-2.100

[5] F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation Forest. *Proc. 8th IEEE ICDM*, pp. 413–422, 2008. doi:10.1109/ICDM.2008.17

[6] K. Hundman, V. Constantinou, C. Laporte, I. Colwell, T. Soderstrom. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. *Proc. KDD '18*, 2018. doi:10.1145/3219819.3219845

[7] N. Davari, B. Veloso, R. P. Ribeiro, P. M. Pereira, J. Gama. Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. *IEEE DSAA*, 2021. doi:10.1109/DSAA53316.2021.9564181

[8] B. Veloso, R. P. Ribeiro, J. Gama, P. M. Pereira. The MetroPT dataset for predictive maintenance. *Scientific Data* 9:764, 2022. doi:10.1038/s41597-022-01877-3

[9] T. P. Carvalho, F. A. A. M. N. Soares, R. Vita, R. P. Francisco, J. P. Basto, S. G. S. Alcalá. A systematic literature review of machine learning methods applied to predictive maintenance. *Computers & Industrial Engineering* 137:106024, 2019. doi:10.1016/j.cie.2019.106024

[10] S. M. Lundberg, S.-I. Lee. A Unified Approach to Interpreting Model Predictions. *NeurIPS 30*, 2017.

[11] S. M. Lundberg et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2(1):56–67, 2020. doi:10.1038/s42256-019-0138-9

[12] J. Montiel et al. River: machine learning for streaming data in Python. *Journal of Machine Learning Research* 22(110):1–8, 2021.

Dataset: N. Davari, B. Veloso, R. Ribeiro, J. Gama. MetroPT-3 Dataset. UCI Machine Learning Repository, 2021. doi:10.24432/C5VW3R
