"""Page 6: Explainability — global SHAP, sensor rollup, per-alarm explanations."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, MODEL_LABEL, R, chart_note, csv, js, page_intro, page_setup, pill, style_fig

page_setup("Explainability", "🔍")
page_intro("Explainability", "Use global and event-level attributions to understand model behaviour. SHAP values show model influence, not physical causation or a confirmed root cause.")

c1, c2 = st.columns(2)
for col, f, title, color in ((c1, "shap_rf_importance.csv", "Random Forest — what drives a failure warning", COLORS[0]),
                             (c2, "shap_if_importance.csv", "Isolation Forest — what makes a reading anomalous", COLORS[2])):
    d = csv(f).head(15)[::-1]
    fig = go.Figure(go.Bar(x=d["mean_abs_shap"], y=d["feature"], orientation="h", marker_color=color))
    fig.update_xaxes(title="mean |SHAP value|")
    col.plotly_chart(style_fig(fig, 460, title), width="stretch")
chart_note("Bars rank features by average absolute SHAP value across the evaluated sample. Longer bars mean the model was more sensitive to that feature.", "It reveals which engineered signals most influence each model’s output.", "Importance is model-specific and is not a causal explanation of a machine failure.")

st.subheader("Sensor contribution analysis")
st.caption("SHAP importance summed over every engineered feature that derives from the same physical sensor.")
a = csv("shap_rf_sensor.csv").assign(model="Random Forest")
b = csv("shap_if_sensor.csv").assign(model="Isolation Forest")
both = pd.concat([a, b])
both["share"] = both.groupby("model")["mean_abs_shap"].transform(lambda s: s / s.sum())
fig = px.bar(both, x="sensor", y="share", color="model", barmode="group", color_discrete_sequence=[COLORS[0], COLORS[2]])
fig.update_yaxes(tickformat=".0%", title="share of total |SHAP|")
st.plotly_chart(style_fig(fig, 340), width="stretch")
chart_note("Each bar aggregates the importance of engineered features derived from one original sensor; percentages sum to 100% within each model.", "It gives a sensor-level view without hiding the detailed feature table above.")

st.subheader("How feature values move the Random Forest's prediction")
vals = pd.read_parquet(R / "shap_rf_values.parquet")
feats = pd.read_parquet(R / "shap_rf_features.parquet")
top = csv("shap_rf_importance.csv")["feature"].head(12).tolist()
f = st.selectbox("Feature", top)
fig = px.scatter(x=feats[f], y=vals[f], opacity=0.5, color_discrete_sequence=[COLORS[0]],
                 labels={"x": f"{f} (z-score vs. training)", "y": "SHAP value (→ failure warning)"})
st.plotly_chart(style_fig(fig, 320), width="stretch")
chart_note("Each point is an evaluated observation. The horizontal axis is the scaled feature value and the vertical axis is its contribution to the Random Forest output.", "It shows whether a feature’s effect is stable, nonlinear, or context-dependent.")

st.subheader("Individual alarm explanations")
exps = js("alarm_explanations.json") or []
if not exps:
    st.info("No alarm explanations were produced.")
    st.stop()
labels = [f"{e['episode_start'][:16]} · {MODEL_LABEL[e['source_model']]} · {e['episode_minutes']} min"
          + (f" · failure #{e['overlaps_failure_id']}" if e.get("overlaps_failure_id") else "") for e in exps]
only = st.toggle("Only alarms that overlap a reported failure", value=False)
idx = [i for i, e in enumerate(exps) if e.get("overlaps_failure_id") or not only]
i = st.selectbox("Alarm episode", idx, format_func=lambda k: labels[k])
e = exps[i]
truth = (pill(f"overlaps reported failure #{e['overlaps_failure_id']}", "bad") if e.get("overlaps_failure_id")
         else pill("no reported failure — possible false alarm or unreported event", "warn"))
st.markdown(f"Peak minute **{e['timestamp'][:16]}** · episode {e['episode_start'][:16]} → {e['episode_end'][:16]} "
            f"({e['episode_minutes']} alarm minutes) · {truth}", unsafe_allow_html=True)
m = st.columns(3)
m[0].metric("Score ÷ threshold", f"{e['score_to_threshold']:.2f}×" if e.get("score_to_threshold") else "—")
m[1].metric("RF probability of warning/failure window", f"{e['failure_probability']:.1%}")
m[2].metric("Probability calibrated?", "yes (Platt, validation)" if e["probability_is_calibrated"] else "no")

charts = (("largest_deviations_z", "Changed most vs. normal (z)", COLORS[0]),
          ("isolation_forest_shap", "Isolation Forest SHAP", COLORS[2]),
          ("autoencoder_error_share", "Autoencoder reconstruction-error share", COLORS[6]),
          ("random_forest_shap", "Random Forest SHAP", COLORS[1]))
for row in (charts[:2], charts[2:]):
    cols = st.columns(2)
    for c, (key, title, color) in zip(cols, row):
        d = pd.DataFrame(e.get(key, []))
        if d.empty:
            continue
        fig = go.Figure(go.Bar(x=d["value"][::-1], y=d["feature"][::-1], orientation="h", marker_color=color))
        c.plotly_chart(style_fig(fig, 330, title), width="stretch")
chart_note("The four views use different definitions: deviation from training, Isolation Forest contribution, Autoencoder reconstruction-error share, and Random Forest contribution.", "Together they compare what looked unusual with what each model used.", "Bar lengths are not comparable across different models or attribution methods.")
top_dev = e["largest_deviations_z"][0]
st.markdown(f"**Plain-language reading:** the most unusual signal was `{top_dev['feature']}` at "
            f"{top_dev['value']:+.1f} standard deviations from its training-period mean; the Isolation Forest "
            f"attributes most of the anomaly to `{e['isolation_forest_shap'][0]['feature']}`, and the autoencoder "
            f"reconstructs `{e['autoencoder_error_share'][0]['feature']}` worst "
            f"({e['autoencoder_error_share'][0]['value']:.0%} of its error).")
