"""Sonder dashboard — Page 1: Project Overview.

Run from the project root:  streamlit run dashboard/Overview.py
"""
import pandas as pd
import streamlit as st

from common import MODELS, MODEL_LABEL, chart_note, csv, js, page_intro, page_setup, pill

page_setup("Overview")

page_intro("Sonder", "An adaptive machine-learning framework for investigating early failure detection under changing industrial conditions. This is a historical research replay, not a live connection to a train.")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("""
**Research objective.** Evaluate whether combining *anomaly detection*, *data-drift
detection* and *drift-triggered adaptation* improves early failure detection on a real
industrial asset, compared with a model that is trained once and left alone.

**Questions investigated**
1. Can failures be flagged before they are reported?
2. Do sensor patterns change over time (data/covariate drift)?
3. Can the system tell when its model is becoming unreliable?
4. Does an adaptive model beat a fixed one — and at what cost?
5. Can each alarm be explained in terms of sensor readings?

Anomaly ≠ failure, data drift ≠ concept drift, and drift ≠ failure: Sonder keeps these distinct.
""")
with c2:
    insp = js("dataset_inspection.json")
    pre = js("preprocessing_summary.json")
    st.markdown("**Dataset — MetroPT-3 (UCI, DOI 10.24432/C5VW3R)**")
    st.markdown("Air production unit (compressor) of a Porto metro train.")
    a, b = st.columns(2)
    a.metric("Raw records", f"{insp['n_rows'] / 1e6:.2f} M", help=f"{insp['n_rows']:,} readings")
    b.metric("Sensors", f"{insp['n_columns'] - 1}")
    a.metric("Sampling", f"{insp['median_sampling_seconds']:.0f} s")
    b.metric("Reported failures", f"{len(pre['failures'])}")
    st.caption(f"{insp['start']} → {insp['end']} · {insp['gaps_over_1h']} gaps > 1 h "
               f"(longest {insp['longest_gap_hours']:.1f} h) · {insp['duplicate_rows']} duplicates · "
               f"{sum(insp['missing_per_column'].values())} missing values")

st.subheader("System architecture")
st.caption("The common preparation path branches into complementary anomaly and failure-prediction analyses, then feeds evidence, explanation, and adaptation evaluation.")
st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=.55; ranksep=.55;
  node [shape=box, style="rounded,filled", fillcolor="#192633", color="#2ccab8", fontcolor="#e5edf5", fontname="Helvetica", fontsize=12, penwidth=1.2, margin=".18,.12"];
  edge [color="#5b6b80"];
  ing [label="Data ingestion"];
  pre [label="Preprocessing\\n1-minute causal series"];
  fe  [label="Feature engineering\\ntrailing statistics + differences"];
  an  [label="Unsupervised anomaly detection\\nIsolation Forest · Autoencoder · LSTM-AE"];
  fp  [label="Supervised warning prediction\\nRandom Forest · Logistic Regression"];
  dr  [label="Data-drift monitoring\\nADWIN · Page-Hinkley · KS", fillcolor="#2b2519", color="#f2ab38"];
  ad  [label="Adaptive replay\\nrecalibrate / retrain", fillcolor="#2b2519", color="#f2ab38"];
  ev  [label="Evaluation + explainability\\nevent outcomes · SHAP · costs"];
  db  [label="Sonder research dashboard", fillcolor="#162b28", color="#4ade80"];
  ing -> pre -> fe; fe -> an; fe -> fp; {rank=same; an; fp}; an -> dr; fp -> dr; dr -> ad; an -> ev; fp -> ev; ad -> ev; ev -> db;
}
""")
chart_note("Read top-to-bottom. Amber stages monitor distribution change and replay adaptation; turquoise stages create model outputs.", "It separates failure prediction from drift monitoring, so a drift marker is never treated as a failure alarm.")

st.divider()
st.subheader("Current model status")
an = js("anomaly_models.json") or {}
sup = js("supervised_models.json") or {}
run = js("run_info.json")
rows = []
for name, m in an.items():
    p = MODELS / f"{name}.joblib"
    rows.append({"Model": MODEL_LABEL.get(name, name), "Type": "Unsupervised anomaly detector",
                 "Decision rule": f"score > {m['threshold']:.4g} (99.5th pct of normal train scores)",
                 "Train time (s)": round(m["fit_seconds"], 1),
                 "Saved": pd.Timestamp(p.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M") if p.exists() else "—"})
for name, m in sup.items():
    p = MODELS / f"{name}.joblib"
    rows.append({"Model": MODEL_LABEL.get(name, name), "Type": "Supervised early-warning classifier",
                 "Decision rule": f"P(warn) > {m['threshold']:.3f} ({'calibrated' if m['calibrated'] else 'uncalibrated'})",
                 "Train time (s)": round(m["fit_seconds"], 1),
                 "Saved": pd.Timestamp(p.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M") if p.exists() else "—"})
tab_a, tab_b = st.tabs(["Unsupervised anomaly detectors", "Supervised warning models"])
with tab_a:
    st.dataframe(pd.DataFrame(rows).query("Type == 'Unsupervised anomaly detector'"), hide_index=True, width="stretch")
    st.caption("These learn the shape of normal training behaviour; their scores are not failure probabilities.")
with tab_b:
    st.dataframe(pd.DataFrame(rows).query("Type == 'Supervised early-warning classifier'"), hide_index=True, width="stretch")
    st.caption("These use maintenance-derived labels. Their combined target includes the pre-failure horizon and the reported failure period.")

ac = csv("adaptive_comparison.csv")
if len(ac):
    s = ac[ac["split"] == "stream"]
    st.markdown("**Adaptive runs completed:** " + " ".join(
        pill(f"{MODEL_LABEL.get(r.base_model, r.base_model)} · {r.strategy} · {r.n_adaptations} updates", "info")
        for r in s.itertuples()), unsafe_allow_html=True)
st.caption(f"Pipeline last completed {run['completed'][:19]} · total runtime {run['timings_seconds']['total'] / 60:.1f} min on CPU")

sp = pre["splits"]
st.subheader("Chronological dataset split")
st.caption("Time—not random sampling—keeps future operating conditions and documented failures out of initial training.")
st.dataframe(pd.DataFrame([{"Split": k, "From": v["start"][:16], "To": v["end"][:16],
                            "Minutes": f"{v['minutes']:,}", "Warning/failure minutes": f"{v['warn_minutes']:,}",
                            "Failures inside": ", ".join(f"#{i}" for i in v["failures"]) or "none"}
                           for k, v in sp.items()]), hide_index=True, width="stretch")
