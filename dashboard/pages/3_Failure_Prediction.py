"""Page 3: Failure Prediction — machine health at a chosen moment."""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (CFG, COLORS, MODEL_LABEL, MODELS, chart_note, features, js, legend_note, page_intro, page_setup, pill,
                    shade_failures, static_scores, style_fig)
from src.explainability import tree_shap

page_setup("Failure Prediction", "⚠️")
page_intro("Failure prediction & machine health", "Inspect how the saved models responded at a chosen moment in the historical replay. Scores describe model output; they do not establish a live machine state or physical fault cause.")


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    out = {"scaler": joblib.load(MODELS / "scaler.joblib")}
    for n in ("isolation_forest", "random_forest"):
        out[n] = joblib.load(MODELS / f"{n}.joblib")
    return out


feats = features()
sc = static_scores()
an = js("anomaly_models.json")
sup = js("supervised_models.json")
M = load_models()
feat_cols = M["scaler"].columns

exps = js("alarm_explanations.json") or []
jump = ["(choose a time manually)"] + [
    f"{e['episode_start'][:16]} · {MODEL_LABEL[e['source_model']]} alarm · {e['episode_minutes']} min"
    + (f" · overlaps failure #{e['overlaps_failure_id']}" if e.get("overlaps_failure_id") else " · no reported failure")
    for e in exps]
c1, c2, c3 = st.columns([3, 2, 2])
pick = c1.selectbox("Jump to a recorded historical alarm episode", jump)
if pick != jump[0]:
    default_ts = pd.Timestamp(exps[jump.index(pick) - 1]["timestamp"])
else:
    default_ts = pd.Timestamp("2020-07-15 14:00")
d = c2.date_input("Date", default_ts.date(), min_value=feats.index.min().date(), max_value=feats.index.max().date())
t = c3.time_input("Time", default_ts.time(), step=60)
target = pd.Timestamp.combine(d, t)
pos = int(feats.index.searchsorted(target))
pos = min(pos, len(feats) - 1)
ts = feats.index[pos]
if abs(ts - target) > pd.Timedelta(minutes=5):
    st.info(f"No data at {target}; showing the next available minute {ts}.")

row = sc.iloc[pos]
z = M["scaler"].transform(feats.iloc[[pos]][feat_cols])

alarms = {m: int(row[f"{m}_alarm"]) for m in an}
rf_alarm = int(row["random_forest_alarm"])
if rf_alarm:
    status, kind = "EARLY FAILURE WARNING", "bad"
elif any(alarms.values()):
    status, kind = "ANOMALOUS BEHAVIOUR (not a failure prediction)", "warn"
else:
    status, kind = "NORMAL", "ok"
st.markdown(f"### Historical replay · {ts:%Y-%m-%d %H:%M} &nbsp; {pill(status, kind)}", unsafe_allow_html=True)

cols = st.columns(len(an) + 1)
for c, (m, meta) in zip(cols, an.items()):
    s = row[f"{m}_score"]
    ratio = s / meta["threshold"] if np.isfinite(s) else float("nan")
    typ = "reconstruction error" if "autoencoder" in m else "anomaly score"
    c.metric(f"{MODEL_LABEL[m]} · {typ}", f"{s:.4g}" if np.isfinite(s) else "n/a",
             f"{ratio:.2f}× threshold · {'alarm active' if alarms[m] else 'no sustained alarm'}" if np.isfinite(ratio) else "no full window", delta_color="off")
p = row["random_forest_prob"]
cols[-1].metric("Random Forest P(warning/failure window)", f"{p:.1%}",
                f"threshold {sup['random_forest']['threshold']:.1%}", delta_color="off")
st.caption("The supervised target covers the 2-hour pre-failure warning period **and** the reported failure interval; "
           "an in-failure alarm is detection, not advance prediction. Anomaly scores are unitless distances from normal behaviour, not probabilities. "
           + ("The Random Forest probability is Platt-calibrated on the validation period (May 15 – Jun 15)."
              if sup["random_forest"]["calibrated"] else "The Random Forest output is NOT calibrated."))

# context trace
lo, hi = max(0, pos - 24 * 60), min(len(sc), pos + 6 * 60)
ctx = sc.iloc[lo:hi]
fig = go.Figure()
for i, m in enumerate(an):
    fig.add_trace(go.Scatter(x=ctx.index, y=ctx[f"{m}_score"] / an[m]["threshold"], name=f"{MODEL_LABEL[m]} (score ÷ threshold)",
                             line=dict(color=COLORS[i], width=1.3)))
fig.add_trace(go.Scatter(x=ctx.index, y=ctx["random_forest_prob"] / sup["random_forest"]["threshold"],
                         name="Random Forest (P ÷ threshold)", line=dict(color=COLORS[3], width=1.3)))
fig.add_hline(y=1, line_dash="dash", line_color="#8b9bb0", annotation_text="alarm level")
fig.add_vline(x=ts, line_color="#e6edf3")
shade_failures(fig, ctx.index[0], ctx.index[-1])
fig.update_yaxes(type="log", title="relative to threshold")
st.plotly_chart(style_fig(fig, 330, "24 h before → 6 h after the selected minute"), width="stretch")
legend_note()
chart_note("All lines are score divided by that model’s alarm threshold; the dashed line at 1.0 is an instantaneous threshold crossing. The vertical line marks the selected minute. The y-axis is logarithmic to show very small and very large ratios together.", "It lets you compare when each model becomes unusual relative to its own threshold.", "Crossing 1.0 alone is not necessarily a sustained alarm; persistence rules determine alarms.")

st.subheader("What is driving this reading?")
st.caption("Deviation from normal and model contribution answer different questions: a large z-score is unusual relative to training data, while SHAP estimates influence on one model output.")
left, mid = st.columns(2)
dev = pd.Series(z[0], index=feat_cols)
top = dev.abs().sort_values(ascending=False).head(10).index
left.markdown("**Largest deviations from normal** (z-score vs. training period)")
left.bar_chart(dev[top][::-1], horizontal=True, color=COLORS[0])

if_sh = pd.Series(-tree_shap(M["isolation_forest"].model, z, feat_cols, positive_class=None)[0], index=feat_cols)
t2 = if_sh.abs().sort_values(ascending=False).head(10).index
mid.markdown("**Isolation Forest SHAP** (positive = pushes toward anomalous)")
mid.bar_chart(if_sh[t2][::-1], horizontal=True, color=COLORS[2])

rf_sh = pd.Series(tree_shap(M["random_forest"].model, z, feat_cols, positive_class=1)[0], index=feat_cols)
t3 = rf_sh.abs().sort_values(ascending=False).head(10).index
left, right = st.columns(2)
left.markdown("**Random Forest SHAP** (positive = pushes toward combined warning/failure target)")
left.bar_chart(rf_sh[t3][::-1], horizontal=True, color=COLORS[1])
right.info("Logistic Regression remains part of the offline five-model comparison. This detailed view focuses on the saved Random Forest and Isolation Forest because they support the available local explanations.")
