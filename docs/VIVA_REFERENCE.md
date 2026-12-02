# Sonder — viva reference

## Five likely questions

**Which dataset?** MetroPT-3 from UCI (DOI `10.24432/C5VW3R`): approximately 1.5 million 10-second readings from the air-production unit of a Porto metro train. The CSV has no class label; four reported air-leak maintenance intervals supply labels.

**Which models?** Isolation Forest, dense Autoencoder, LSTM Autoencoder, Random Forest and Logistic Regression. ADWIN, Page-Hinkley and KS are drift monitors, not failure classifiers.

**What was the final outcome?** The corrected held-out-event evaluation separates advance warning from detection after onset. Static Autoencoder issued the only primary static early warning for event #4 (59 minutes), but had high false-alarm burden. Several alarms previously counted as event detections were post-onset and are now reported as detection delays. With only one test event, no strategy is proven reliably superior.

**Why this topic?** Predictive-maintenance models can become unreliable as sensor behaviour changes. Sonder tests whether monitoring and cautiously adapting a model improves early warning without creating unacceptable false alarms.

**What preprocessing was done?** Parse timestamps, remove duplicates, sort, aggregate 10-second data to one-minute bins, forward-fill only gaps up to five minutes, drop longer gaps, create causal rolling/difference features, generate maintenance-report labels, split chronologically, and fit scaling only on normal training data.

## Technical essentials

- **Sensors/features:** seven analogue variables (pressures, temperatures/current) and eight digital operational signals. Features include raw readings, 10/60-minute trailing mean/std/min/max, duty cycles and first differences. Trailing windows prevent future leakage.
- **Labels:** `y_prefail` is two hours before onset only; `y_fail` is the reported interval; `y_warn` is the retained combined target. A failure-period alarm is detection, not early prediction.
- **Splitting/imbalance:** train/validation/test are chronological, never random. Test has 391 combined positive minutes of 93,412. Class weighting is used for supervised training; the final test set is never balanced.
- **Scaling:** `FeatureScaler` is fit on normal training rows only; applying a test distribution never changes the fitted centre/scale.
- **Isolation Forest:** 200 trees, max sample 4096; rare/easily isolated points receive higher anomaly scores. The 99.5th percentile normal-training score sets its alarm threshold.
- **Autoencoders:** dense 32→8 bottleneck and LSTM sequence-to-sequence reconstruction models. Mean squared reconstruction error is the anomaly score, not a probability. LSTM sequences are 30 minutes and do not bridge time gaps.
- **Supervised models:** Random Forest (200 trees, depth 12, leaf minimum 20) and Logistic Regression (`C=0.1`) predict the combined warning/failure label. Calibration and threshold selection are validation-only.
- **Persistence:** an alarm requires at least 60% above-threshold readings in the last 15 minutes. This blocks isolated spikes.
- **Drift:** ADWIN and Page-Hinkley process hourly standardised sensor means and model score. This is covariate/score drift. Concept drift means the relationship between inputs and target changed, and is not proven here.
- **Adaptation:** static, monitor-only, recalibration, drift-triggered retraining, periodic retraining, and label-delayed RF updating are replayed chronologically. A 24-hour label delay, detector agreement, cooldown, and exclusion of alarmed minutes reduce—but do not eliminate—contamination risk.
- **Metrics:** precision, recall, F1, specificity, ROC-AUC, Average Precision, confusion counts, false-alarm episodes/day, lead time and detection delay. Average Precision is the area under the precision-recall step curve, not trapezoidal PR-AUC.
- **Event evaluation:** early-warning recall asks whether an alarm began before onset in the defined horizon; failure-detection recall asks whether one began during the interval. They must not be conflated.
- **SHAP:** global mean absolute SHAP values show which features influence a model's score; local values explain one prediction. They indicate model association, not physical causation.

## Exact evidence to cite

Use `results/report_tables/evaluation_metrics_explicit.csv` and `event_outcomes_explicit.csv` for final numerical claims. The always-normal reference has 99.58% test accuracy but 0 recall, demonstrating why accuracy alone is misleading. The core limitation is the single held-out documented failure event; Sonder is a research comparison, not production-ready fault prediction.
