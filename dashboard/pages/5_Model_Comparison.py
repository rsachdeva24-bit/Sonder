"""Page 5: Model Comparison — static vs. drift-aware vs. adaptive."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, MODEL_LABEL, STRAT_LABEL, chart_note, csv, page_intro, page_setup, style_fig

page_setup("Model Comparison", "⚖️")
page_intro("Model comparison", "Compare saved static and adaptive strategies under a clearly selected historical protocol. Accuracy is included in the detailed data, but imbalance makes event outcomes, precision/recall, and alarm burden more informative.")

ac = csv("adaptive_comparison.csv")
sm = csv("static_model_metrics.csv")
ev = csv("adaptive_events.csv")
wk = csv("weekly_metrics.csv", parse_dates=["week"])
explicit = csv("report_tables/evaluation_metrics_explicit.csv")
explicit_events = csv("report_tables/event_outcomes_explicit.csv")

# The saved historical summaries use a combined event definition. Prefer the
# explicit evidence refresh when present, while retaining timing/adaptation costs.
if len(explicit):
    refreshed_cols = [c for c in explicit.columns if c not in {"model", "split", "family", "base_model", "strategy"}]
    exp = explicit[["model", "split", *refreshed_cols]]
    ac = ac.drop(columns=[c for c in refreshed_cols if c in ac], errors="ignore").merge(exp, on=["model", "split"], how="left")
    sm = sm.drop(columns=[c for c in refreshed_cols if c in sm], errors="ignore").merge(exp, on=["model", "split"], how="left")
    ev = explicit_events

part = st.radio("Evaluation period", ["stream", "test"], horizontal=True,
                format_func=lambda p: {"stream": "Stream: validation + test (May 15 → Sep 1, failures #2-#4)",
                                       "test": "Test only (Jun 15 → Sep 1, failure #4)"}[p])
a = ac[ac["split"] == part].copy()
a["Model"] = a["base_model"].map(MODEL_LABEL)
a["Strategy"] = a["strategy"].map(STRAT_LABEL)
available = list(dict.fromkeys(a["Model"].dropna()))
selected_models = st.multiselect("Base models to compare", available, default=available)
a = a[a["Model"].isin(selected_models)]
events_in_period = int(a["events_total"].max()) if len(a) else 0
st.markdown(f"<div class='dg-context'><b>Evaluation context:</b> {part.title()} period · {events_in_period} documented failure event(s) represented · all dependent views below use this selection.</div>", unsafe_allow_html=True)

st.subheader("Adaptation strategy comparison")
show = a[["Model", "Strategy", "precision", "recall", "f1", "pr_auc", "roc_auc", "false_alarm_rate",
          "events_early_warned", "events_failure_detected", "events_total", "mean_lead_time_min", "mean_delay_min",
          "false_alarm_episodes_per_day", "n_adaptations", "mean_adapt_seconds", "wall_seconds"]]
st.dataframe(show.rename(columns={"pr_auc": "Average Precision", "roc_auc": "ROC-AUC", "false_alarm_rate": "FAR",
                                  "events_early_warned": "early warnings", "events_failure_detected": "in-failure detections", "events_total": "events",
                                  "mean_lead_time_min": "lead (min)", "mean_delay_min": "delay (min)",
                                  "false_alarm_episodes_per_day": "false alarms/day",
                                  "n_adaptations": "updates", "mean_adapt_seconds": "s/update",
                                  "wall_seconds": "total s"}).style.format(precision=3),
             hide_index=True, width="stretch")
st.caption("Point-wise metrics score every minute against the combined warning/failure target. ROC-AUC and Average Precision use "
           "score ÷ current threshold so that model versions with different score scales are comparable. "
           "Event metrics are separate: an early warning must begin before onset inside the 2-hour horizon; an alarm after onset is in-failure detection, not advance prediction.")
chart_note("The table separates classification, event outcomes, false-alarm burden, and adaptation cost in one downloadable view.", "Compare strategies only within the selected evaluation period and base model.", "A lower false-alarm rate is not automatically better if it comes with missed events.")

c1, c2 = st.columns(2)
metric_choice = c1.selectbox("Classification metric", ["precision", "recall", "f1", "pr_auc", "roc_auc"],
                             format_func=lambda x: {"pr_auc": "Average Precision", "roc_auc": "ROC-AUC"}.get(x, x.title()))
fig = px.bar(a, x="Strategy", y=metric_choice, color="Model", barmode="group", color_discrete_sequence=COLORS)
fig.for_each_annotation(lambda x: x.update(text=x.text.split("=")[-1]))
c1.plotly_chart(style_fig(fig, 380, f"{metric_choice.replace('_', ' ').title()} by strategy"), width="stretch")
fig = px.bar(a, x="Strategy", y="false_alarm_episodes_per_day", color="Model", barmode="group",
             color_discrete_sequence=COLORS)
c2.plotly_chart(style_fig(fig, 380, "False-alarm episodes per day (lower is better)"), width="stretch")

st.subheader("Early warnings, late detections, and misses")
e = ev[ev["split"] == part].copy()
if len(e):
    e[["base", "strategy"]] = e["model"].str.split("|", expand=True)
    e["Run"] = e["base"].map(MODEL_LABEL) + " · " + e["strategy"].map(STRAT_LABEL)
    e = e[e["base"].map(MODEL_LABEL).isin(selected_models)]
    left, right = st.columns(2)
    fig = px.bar(e[e["early_warned"]], x="Run", y="lead_time_min", color=e[e["early_warned"]]["failure_id"].astype(str), barmode="group", color_discrete_sequence=COLORS[4:], labels={"lead_time_min": "minutes before onset", "color": "failure"})
    left.plotly_chart(style_fig(fig, 340, "Successful early-warning lead time"), width="stretch")
    fig = px.bar(e[e["failure_detected"]], x="Run", y="delay_min", color=e[e["failure_detected"]]["failure_id"].astype(str), barmode="group", color_discrete_sequence=COLORS[1:], labels={"delay_min": "minutes after onset", "color": "failure"})
    right.plotly_chart(style_fig(fig, 340, "In-failure detection delay"), width="stretch")
    chart_note("The left chart contains only alarms that began before documented onset; the right contains only alarms that began after onset. Missing cases are listed below rather than shown as zero.", "It prevents late detection from being mistaken for advance warning.")
    missed = e[~e["combined_detected"]]
    if len(missed):
        st.caption("Missed failures (no bar): " + "; ".join(f"{r.Run} → #{r.failure_id}" for r in missed.itertuples()))

st.subheader("Confusion matrix explorer")
runs = a.reset_index(drop=True)
run_label = runs.apply(lambda r: f"{r.Model} · {r.Strategy}", axis=1)
choice = st.selectbox("Choose a model-strategy run", range(len(runs)), format_func=lambda i: run_label.iloc[i])
for i in [choice]:
    r = runs.iloc[i]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    fig = go.Figure(go.Heatmap(z=np.log1p(cm), x=["no alarm", "alarm"], y=["normal", "warn/fail"], showscale=False,
                               colorscale=[[0,"#131c27"],[0.5,"#1f6f68"],[1,"#2dd4bf"]], text=[[f"{v:,}" for v in rr] for rr in cm], texttemplate="%{text}"))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig, 360, f"{r.Model} · {r.Strategy}"), width="stretch")
st.caption("Rows are actual labels; columns are predicted alarm states. TP = alarm during a positive target minute; FP = alarm during a normal minute; FN = missed positive minute; TN = correctly quiet normal minute.")

st.subheader("Performance over time (weekly)")
metric = st.selectbox("Weekly metric", ["false_alarm_rate", "alarm_rate", "recall", "precision"])
w = wk[wk["minutes"] >= 1440].copy() if "minutes" in wk else wk.copy()  # skip partial weeks
w[["base", "strategy"]] = w["model"].str.split("|", expand=True)
base = st.selectbox("Base model", sorted(w["base"].unique()), format_func=lambda m: MODEL_LABEL.get(m, m))
w = w[w["base"] == base]
fig = px.line(w, x="week", y=metric, color=w["strategy"].map(STRAT_LABEL), markers=True,
              color_discrete_sequence=COLORS)
st.plotly_chart(style_fig(fig, 340), width="stretch")

st.subheader("Five primary models — static baseline")
s = sm.copy()
s["Model"] = s["model"].map(MODEL_LABEL)
with st.expander("Show complete static baseline table", expanded=False):
    st.dataframe(s[["Model", "family", "split", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate",
                "events_detected", "events_total", "mean_lead_time_min", "mean_delay_min",
                "false_alarm_episodes_per_day", "fit_seconds"]].style.format(precision=3),
                 hide_index=True, width="stretch")
st.caption("Supervised models choose their threshold and calibration on the validation period, so their "
           "validation scores are optimistic by construction; the test row is the honest one.")
