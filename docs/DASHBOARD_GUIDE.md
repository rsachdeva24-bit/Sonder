# Sonder dashboard guide

The dashboard reads saved experiment artifacts only. It does not retrain models during navigation. Launch with `streamlit run dashboard/Overview.py` from the repository root.

## Explore

### Overview

**Dataset at a glance** uses `results/dataset_inspection.json` and `results/preprocessing_summary.json`. It reports raw rows, sensor count, nominal sampling interval, and documented failures. The large reading count is telemetry volume, not independent failure evidence. A viva question: *Why is four failures a limitation despite 1.52M readings?* Answer: failure-level generalisation depends on independent labelled events, not adjacent sensor rows.

**System architecture** is a faithful diagram of `train.py`: ingestion → preprocessing → causal features, branching into unsupervised anomaly detection and supervised warning prediction; data-drift monitoring informs replayed adaptation; evaluation and SHAP inform the dashboard. Amber means monitoring/adaptation; turquoise means modelling/evidence. It does not mean every model is adapted.

**Model status and chronological split** use `results/anomaly_models.json`, `results/supervised_models.json`, `results/run_info.json`, and `results/preprocessing_summary.json`. The split is chronological to prevent future operating conditions influencing training. The model tabs distinguish anomaly scores from supervised probabilities.

### Sensor Monitoring

**Sensor readings over time** uses `data/processed/minute_data.parquet` and `results/static_scores.parquet`. X is historical time; each row has the selected sensor’s native recorded value (units are not asserted where dataset metadata does not specify one). Colour identifies sensor, red dots identify selected-model sustained alarm minutes, amber is the two-hour warning horizon, and red is the reported failure interval. Missing lines are data gaps. It supports pattern inspection, not causal claims.

**Selected-window summary** reports mean, standard deviation, minimum, maximum, training mean, and selected-window mean shift in training standard deviations. The shift is descriptive, not an ADWIN/Page-Hinkley decision. Question: *Why time-series views?* Answer: predictive maintenance depends on how values evolve before documented maintenance, not only their isolated values.

### Failure Prediction

**Historical moment controls and score cards** use saved models, `results/static_scores.parquet`, `anomaly_models.json`, and `supervised_models.json`. Score cards show anomaly score/reconstruction error or calibrated Random Forest probability, its threshold ratio, and whether the persistence rule has yielded an alarm. The Random Forest target is combined warning/failure, so probability is not a probability of failure exactly two hours ahead.

**Model response timeline** plots score divided by threshold on a logarithmic y-axis; 1.0 is instantaneous threshold crossing and the vertical line is the selected moment. Read coloured bands as report-derived context. A crossing need not be a sustained alarm.

**Why this reading?** combines scaled deviation, Isolation Forest SHAP, and Random Forest SHAP from actual model calculations. Deviation means unusual against training data; SHAP means contribution to a specific model output. Neither establishes physical cause.

## Investigate

### Data Drift

**Detector cards and timeline** use `results/drift_signals.parquet` and `results/drift_events_offline.csv`. Circles are ADWIN and diamonds are Page-Hinkley detections on hourly standardised signals. Red/amber bands retain failure context. A marker is a detected distribution/score change, not a failure prediction and not proof of concept drift.

**Individual signal view** has hourly training-standardised values on y and time on x; vertical markers are detections for the chosen signal. It permits inspection of local context, while not assigning a physical unit to standardised values.

**KS heatmap and two-period histogram** use `results/ks_drift.csv` and processed minute data. Heatmap rows are sensors, columns are comparison-window starts, and colour is KS distance against the configured reference period. Histogram y is normalized density. Larger KS distance means more empirical-distribution difference; p-values do not by themselves make a change operationally meaningful.

**Adaptation history** reads `results/adapt_log_*.json` and `adaptive_comparison.csv`. It logs replayed drift, recalibration, and retraining actions under cooldown and delayed-label safeguards. It is not a production action log.

### Model Comparison

**Evaluation-context selector** controls every strategy chart/table. “Stream” is validation plus test (events #2–#4); “test” is the held-out period (event #4). Do not compare them as identical protocols.

**Adaptation strategy table and metric chart** use `results/report_tables/evaluation_metrics_explicit.csv` when available, plus `adaptive_comparison.csv` for operation cost. Precision, recall and F1 are thresholded point-wise measures. `pr_auc` is Average Precision; ROC-AUC and Average Precision assess ranking, not alarm persistence. False-alarm episodes/day must be read alongside detection outcomes.

**Early warning and late detection charts** use `event_outcomes_explicit.csv`. Left: lead time only for an episode beginning before onset in the two-hour horizon. Right: delay only for an episode beginning after onset. Missing outcomes are listed, never displayed as zero. This is the authoritative distinction between advance warning and in-failure detection.

**Confusion matrix explorer** presents TP/TN/FP/FN for one selected strategy. Rows are actual combined target state and columns are alarm state. The complete static five-model baseline is available in the expander. The always-normal reference is `results/report_tables/always_normal_baseline.csv`; its high test accuracy with zero recall demonstrates imbalance.

**Weekly performance** uses `results/weekly_metrics.csv`; incomplete weeks are omitted. Undefined recall is kept unavailable rather than converted to zero.

### Explainability

**Global feature importance** reads `shap_rf_importance.csv` and `shap_if_importance.csv`. Bars are mean absolute SHAP values, so they show influence magnitude for their own model—not causality or comparable scales across models.

**Sensor contribution** reads the sensor rollups and reports within-model share of total absolute SHAP. **Feature effect scatter** uses `shap_rf_features.parquet` and `shap_rf_values.parquet`; x is training-scaled feature value, y is Random Forest SHAP contribution.

**Individual alarm explanations** read `alarm_explanations.json`. The selected episode shows report overlap, score ratio, probability/calibration status, and four distinct attribution methods. Question: *Does top SHAP feature prove the fault’s cause?* Answer: no; it identifies model reliance for this prediction only.

## Conclude

### Research Results

This page generates statements from `src/findings.py` and saved result CSVs. The comparison table communicates F1, Average Precision, event hits, false-alarm burden and update cost. Correct strict early-warning evidence remains on Model Comparison and in `results/report_tables/event_outcomes_explicit.csv`. Sonder demonstrates trade-offs under a small-event historical replay; it is not proven production-ready fault prediction.

## Model summary

| Model/method | Why used and output | Strength/limitation in Sonder |
|---|---|---|
| Isolation Forest | Unsupervised normality model; higher anomaly score is more unusual. | Cheap reference detector; score is not a failure probability. |
| Autoencoder | Reconstructs normal feature patterns; reconstruction error is score. | Produced the sole primary static early warning for held-out event #4; high false-alarm burden. |
| LSTM Autoencoder | Reconstructs gap-free 30-minute sequences. | Captures temporal sequence; requires complete history and has costly CPU inference. |
| Random Forest | Supervised combined warning/failure probability. | Flexible labelled baseline; one training failure makes generalisation weak. |
| Logistic Regression | Supervised linear combined warning/failure probability. | Interpretable comparator; an in-failure alarm is not advance warning. |
| ADWIN / Page-Hinkley / KS | Detect changes in hourly distribution/score behaviour. | Reliability signals, not failure classifiers or evidence of concept drift. |
