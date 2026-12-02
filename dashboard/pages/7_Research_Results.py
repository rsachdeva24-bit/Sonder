"""Page 7: Research Results — findings computed from the result files."""
import pandas as pd
import streamlit as st

from common import MODEL_LABEL, R, STRAT_LABEL, chart_note, page_intro, page_setup
from src.findings import compute_findings

page_setup("Research Results", "🎓")
page_intro("Research results", "The conclusion of Sonder’s historical research replay: whether adaptation improved reliability compared with models left unchanged, and where the evidence remains too limited to claim a general result.")

f = compute_findings(R)
st.subheader("Main experimental findings")
st.caption("Generated from results/*.csv at page load — re-running the pipeline updates these statements.")
for i, s in enumerate(f["findings"], 1):
    st.markdown(f"**{i}.** {s}")
chart_note("These findings are generated from saved experiment files, not narrative placeholders.", "They summarize the observed trade-offs across the available historical stream.", "Three evaluation-period failures and one held-out test failure cannot establish broad production reliability.")

st.subheader("Comparison of approaches (stream period: validation + test)")
t = pd.DataFrame(f["tables"]["adaptation_effect"])
t["Model"] = t["base_model"].map(MODEL_LABEL)
t["Strategy"] = t["strategy"].map(STRAT_LABEL)
st.dataframe(t[["Model", "Strategy", "f1", "d_f1_vs_static", "pr_auc", "events", "false_alarms_per_day",
                "d_far_vs_static", "updates", "total_seconds"]]
             .rename(columns={"d_f1_vs_static": "ΔF1 vs static", "d_far_vs_static": "Δ false alarms/day",
                              "false_alarms_per_day": "false alarms/day", "pr_auc": "PR-AUC"})
             .style.format(precision=3).background_gradient(subset=["ΔF1 vs static"], cmap="RdYlGn", vmin=-0.2, vmax=0.2),
             hide_index=True, width="stretch")
st.caption("“Events” follows the original stream comparison output; consult the Model Comparison page and explicit event evidence for the strict separation of advance warning and post-onset detection.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Limitations")
    st.markdown("""
- **Only four reported failures** (all air leaks), one of which lies in the training period. Event-level
  results rest on three failures and are not statistically conclusive.
- **Labels are maintenance-report intervals**, not sensor-confirmed onsets. The true onset may precede the
  reported start, so "lead time" is measured against the report, not the physics.
- The data has **gaps of up to 48 h**; long gaps are dropped rather than imputed, so some minutes before
  failures are simply missing.
- Drift detectors operate on hourly aggregates; their parameters were set a priori, not optimised. Different
  settings change how often adaptation fires.
- **Unreleased failures can leak into retraining windows**; we exclude alarmed minutes and released labels,
  but cannot rule out learning an early fault as normal.
- Supervised models see one failure in training; any claim about supervised generalisation is weak.
- Single asset, single failure mode, single season — external validity is untested.
""")
with c2:
    st.subheader("Research contribution")
    st.markdown("""
- An **end-to-end, reproducible evaluation** on real MetroPT-3 data of static vs. drift-monitored vs.
  drift-recalibrated vs. drift-retrained vs. periodically retrained detectors, under a chronological,
  label-delayed protocol.
- A **prequential stream simulation** that separates drift detection from adaptation and measures their
  cost (number of updates, seconds per update) alongside accuracy and false alarms.
- **Per-alarm explanations** combining SHAP, autoencoder error attribution and z-score deviation.
- The combination of these components is established in the literature (see report §2); the contribution
  is the controlled comparison on this dataset, not a new algorithm.
""")
    st.subheader("Future improvements")
    st.markdown("""
- Evaluate on MetroPT-2 or other APU data with more failure events.
- Learn the alarm threshold online (e.g. dynamic thresholding) instead of fixed quantiles.
- Use genuinely incremental models (e.g. River's Half-Space Trees) for per-sample updates.
- Add maintenance-log text and operating context (route, ambient temperature) as covariates.
- Cost-sensitive alarm policy that weighs missed failures against inspection cost.
""")
