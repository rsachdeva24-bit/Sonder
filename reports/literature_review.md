# Sonder — Literature Review and Research Gap Analysis

Every bibliographic entry below was checked against a publisher, DOI-registry, JMLR or
bibliography record before inclusion (November 2026). Summaries of objectives, methods and
limitations are written in our own words.

## 1. Reviewed papers

### [1] A survey on concept drift adaptation
- **Authors:** João Gama, Indrė Žliobaitė, Albert Bifet, Mykola Pechenizkiy, Abdelhamid Bouchachia
- **Year / venue:** 2014, *ACM Computing Surveys* 46(4), pp. 1–37
- **DOI:** [10.1145/2523813](https://doi.org/10.1145/2523813)
- **Objective:** Organise the field of learning under concept drift into a common framework.
- **Methodology:** Survey and taxonomy of drift types (sudden, gradual, incremental, recurring) and of adaptive learners by memory, change detection, learning and loss-estimation components; prequential evaluation guidance.
- **Limitations:** Methodological survey; no domain-specific benchmark and little treatment of delayed or missing labels, which dominate maintenance settings.
- **Relation to Sonder:** Provides the vocabulary (explicit detection + triggered adaptation vs. blind periodic updates) and the prequential protocol we adopt.

### [2] Learning under Concept Drift: A Review
- **Authors:** Jie Lu, Anjin Liu, Fan Dong, Feng Gu, João Gama, Guangquan Zhang
- **Year / venue:** 2019, *IEEE Transactions on Knowledge and Data Engineering*
- **DOI:** [10.1109/TKDE.2018.2876857](https://doi.org/10.1109/TKDE.2018.2876857)
- **Objective:** Review drift detection, understanding (when/how/where) and adaptation.
- **Methodology:** Literature review of error-rate, data-distribution and multiple-hypothesis detectors, and of retraining, ensemble and model-adjustment adaptation.
- **Limitations:** Mostly supervised settings with immediately available labels.
- **Relation to Sonder:** We monitor both data distributions (sensor signals, KS) and a model-output proxy because true error is unavailable without labels.

### [3] Learning from Time-Changing Data with Adaptive Windowing (ADWIN)
- **Authors:** Albert Bifet, Ricard Gavaldà
- **Year / venue:** 2007, *Proceedings of the 2007 SIAM International Conference on Data Mining*
- **DOI:** [10.1137/1.9781611972771.42](https://doi.org/10.1137/1.9781611972771.42)
- **Objective:** A change detector with rigorous false-positive/negative guarantees and no fixed window size.
- **Methodology:** Maintains a variable-length window and drops the older part whenever two sub-windows have statistically different means (Hoeffding-style bound), using exponential histograms for memory efficiency.
- **Limitations:** Univariate; sensitive to the confidence parameter; on autocorrelated signals (daily cycles) it can fire frequently.
- **Relation to Sonder:** One of our two drift detectors (River implementation); our results show exactly the frequent-firing behaviour on cyclic sensor data, which motivated the agreement-plus-cooldown trigger.

### [4] Continuous Inspection Schemes (Page-Hinkley / CUSUM)
- **Author:** E. S. Page
- **Year / venue:** 1954, *Biometrika* 41(1–2), pp. 100–115
- **DOI:** [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)
- **Objective:** Detect a change in the mean of a sequentially observed process as quickly as possible.
- **Methodology:** Cumulative sum of deviations from a reference with a decision threshold (the basis of the Page-Hinkley test).
- **Limitations:** Assumes a stable pre-change mean; threshold trades delay against false alarms; univariate.
- **Relation to Sonder:** Second drift detector, run in two-sided mode on standardised hourly signals.

### [5] Isolation Forest
- **Authors:** Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou
- **Year / venue:** 2008, *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM)*, pp. 413–422
- **DOI:** [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
- **Objective:** Detect anomalies directly by isolation rather than by profiling normal data.
- **Methodology:** Ensembles of random trees; anomalies have shorter average path lengths.
- **Limitations:** Ignores temporal order; scores are relative, not probabilities; axis-parallel splits.
- **Relation to Sonder:** Primary unsupervised detector and the base model in the adaptation experiments (cheap to refit).

### [6] Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding
- **Authors:** Kyle Hundman, Valentino Constantinou, Christopher Laporte, Ian Colwell, Tom Soderstrom
- **Year / venue:** 2018, *Proceedings of the 24th ACM SIGKDD Conference (KDD '18)*
- **DOI:** [10.1145/3219819.3219845](https://doi.org/10.1145/3219819.3219845)
- **Objective:** Detect anomalies in multivariate spacecraft telemetry with few false alarms.
- **Methodology:** LSTM forecasting per channel plus an unsupervised dynamic threshold on smoothed prediction errors and false-positive pruning.
- **Limitations:** Requires per-channel models; thresholding tuned for telemetry; no explicit concept-drift handling.
- **Relation to Sonder:** Motivates our LSTM sequence model and the persistence filter on alarms; their dynamic thresholding is a future-work direction.

### [7] Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry
- **Authors:** Narjes Davari, Bruno Veloso, Rita P. Ribeiro, Pedro M. Pereira, João Gama
- **Year / venue:** 2021, *IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA)*
- **DOI:** [10.1109/DSAA53316.2021.9564181](https://doi.org/10.1109/DSAA53316.2021.9564181)
- **Objective:** Detect failures of a metro train air production unit (the MetroPT setting) from sensor data.
- **Methodology:** Deep-learning autoencoder-style anomaly detection on the APU sensors, evaluated against the maintenance reports.
- **Limitations:** Static models trained once; few failure events; no explicit drift handling or adaptation study.
- **Relation to Sonder:** Closest prior work on the same asset type and the introductory paper of the dataset we use; Sonder adds the drift-monitoring and adaptation comparison.

### [8] The MetroPT dataset for predictive maintenance
- **Authors:** Bruno Veloso, Rita P. Ribeiro, João Gama, Pedro Mota Pereira
- **Year / venue:** 2022, *Scientific Data* 9, article 764
- **DOI:** [10.1038/s41597-022-01877-3](https://doi.org/10.1038/s41597-022-01877-3)
- **Objective:** Release and document a real-world predictive-maintenance benchmark from Porto metro APUs.
- **Methodology:** Describes the sensors, acquisition (1 Hz), and failure reports from the operator.
- **Limitations:** Few, report-based failure labels; documents a later data period than MetroPT-3.
- **Relation to Sonder:** Documents the sensor semantics we rely on (TP2, TP3, H1, DV pressure, oil temperature, motor current, digital valves) and the nature of the labels.

### [9] A systematic literature review of machine learning methods applied to predictive maintenance
- **Authors:** T. P. Carvalho, F. A. A. M. N. Soares, R. Vita, R. P. Francisco, J. P. Basto, S. G. S. Alcalá
- **Year / venue:** 2019, *Computers & Industrial Engineering* 137, article 106024
- **DOI:** [10.1016/j.cie.2019.106024](https://doi.org/10.1016/j.cie.2019.106024)
- **Objective:** Map which ML methods are used in predictive maintenance and on which equipment.
- **Methodology:** Systematic review of published PdM applications.
- **Limitations:** Review predates much drift-aware PdM work; few studies report on non-stationarity.
- **Relation to Sonder:** Confirms Random Forest and neural networks as standard PdM baselines, which we include.

### [10] A Unified Approach to Interpreting Model Predictions (SHAP)
- **Authors:** Scott M. Lundberg, Su-In Lee
- **Year / venue:** 2017, *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*
- **Link:** [papers.nips.cc/paper/7062](https://papers.nips.cc/paper/7062-a)
- **Objective:** Unify additive feature-attribution methods under a game-theoretic definition.
- **Methodology:** Shapley-value-based SHAP values with model-agnostic and model-specific estimators.
- **Limitations:** Attributions explain the model, not causation; correlated features share credit unpredictably.
- **Relation to Sonder:** Basis of all per-alarm and global explanations.

### [11] From local explanations to global understanding with explainable AI for trees
- **Authors:** Scott M. Lundberg, Gabriel Erion, Hugh Chen, Alex DeGrave, Jordan M. Prutkin, Bala Nair, Ronit Katz, Jonathan Himmelfarb, Nisha Bansal, Su-In Lee
- **Year / venue:** 2020, *Nature Machine Intelligence* 2(1), pp. 56–67
- **DOI:** [10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
- **Objective:** Exact, fast SHAP values for tree ensembles and global summaries built from them.
- **Methodology:** TreeSHAP polynomial-time algorithm; global importance from aggregated local values.
- **Limitations:** Tree models only; interventional vs. path-dependent choices affect values.
- **Relation to Sonder:** TreeExplainer is used for both the Random Forest and the Isolation Forest.

### [12] River: machine learning for streaming data in Python
- **Authors:** Jacob Montiel, Max Halford, Saulo Martiello Mastelini, Geoffrey Bolmier, Raphael Sourty, Robin Vaysse, Adil Zouitine, Heitor Murilo Gomes, Jesse Read, Talel Abdessalem, Albert Bifet
- **Year / venue:** 2021, *Journal of Machine Learning Research* 22(110), pp. 1–8
- **Link:** [jmlr.org/papers/v22/20-1380.html](https://jmlr.org/papers/v22/20-1380.html)
- **Objective:** A unified Python library for online / streaming machine learning.
- **Methodology:** Incremental learners, drift detectors and metrics with a one-sample-at-a-time API.
- **Limitations:** Fewer deep-learning options; per-sample processing is slower than vectorised batch code.
- **Relation to Sonder:** Provides the ADWIN and Page-Hinkley implementations.

**Dataset:** Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset*. UCI Machine Learning Repository. [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R)

## 2. Research gap analysis

| Work | Real industrial data | Anomaly detection | Drift detection | Adaptation | Label delay modelled | Explainability | Static vs. adaptive comparison on same asset |
|---|---|---|---|---|---|---|---|
| Gama et al. 2014 [1] | — (survey) | — | ✓ (survey) | ✓ (survey) | partly | — | — |
| Lu et al. 2019 [2] | — (review) | — | ✓ (review) | ✓ (review) | partly | — | — |
| Bifet & Gavaldà 2007 [3] | benchmarks | — | ✓ ADWIN | ✓ (windowing) | — | — | — |
| Liu et al. 2008 [5] | benchmarks | ✓ | — | — | — | — | — |
| Hundman et al. 2018 [6] | ✓ telemetry | ✓ LSTM | — | — | — | — | — |
| Davari et al. 2021 [7] | ✓ metro APU | ✓ deep AE | — | — | — | — | — |
| Carvalho et al. 2019 [9] | (review) | partly | — | — | — | — | — |
| Lundberg et al. 2017/2020 [10, 11] | various | — | — | — | — | ✓ SHAP | — |
| **Sonder (this work)** | ✓ MetroPT-3 | ✓ IF, AE, LSTM-AE | ✓ ADWIN, PH, KS | ✓ recalibrate / retrain / periodic | ✓ 24 h | ✓ SHAP + error + z | ✓ |

**Gap addressed.** The individual building blocks are established; combining anomaly detection,
drift detection and adaptation is not in itself new (surveys [1, 2] describe such pipelines). What
the reviewed work does *not* provide for this asset is a controlled, chronological comparison —
on the same detectors and the same failures — of static, drift-monitored, drift-recalibrated,
drift-retrained and periodically retrained models under realistic label delay, together with the
cost of each update and an explanation for every alarm. Sonder's contribution is that
empirical comparison, not a new algorithm. We make no novelty claim beyond what this review
supports, and our search was not a systematic review, so related work may exist that we missed.
