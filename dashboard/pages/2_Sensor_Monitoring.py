"""Page 2: Sensor Monitoring."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (CFG, COLORS, MODEL_LABEL, chart_note, human_sensor, legend_note, minute_data, page_intro,
                    page_setup, shade_failures, static_scores, style_fig)

page_setup("Sensor Monitoring", "📈")
page_intro("Sensor monitoring", "Explore the historical air-production-unit signals before interpreting model outputs. Gaps are retained as missing observations, not treated as normal operation.")

df = minute_data()
sc = static_scores()
sensors = CFG["dataset"]["analog_sensors"] + CFG["dataset"]["digital_sensors"]
alarm_models = [c[:-6] for c in sc.columns if c.endswith("_alarm")]

c1, c2, c3 = st.columns([2, 3, 2])
dmin, dmax = df.index.min().date(), df.index.max().date()
rng = c1.date_input("Date range", (pd.Timestamp("2020-07-13").date(), pd.Timestamp("2020-07-17").date()),
                    min_value=dmin, max_value=dmax)
chosen = c2.multiselect("Sensors", sensors, default=["TP2", "Reservoirs", "Oil_temperature", "Motor_current"],
                        format_func=human_sensor)
model = c3.selectbox("Highlight abnormal readings from", alarm_models,
                     format_func=lambda m: MODEL_LABEL.get(m, m))

if not isinstance(rng, (tuple, list)) or len(rng) != 2 or not chosen:
    st.info("Pick a start and end date and at least one sensor.")
    st.stop()
t0, t1 = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
win = df.loc[t0:t1, chosen]
al = sc.loc[t0:t1, f"{model}_alarm"].astype(bool)
if win.empty:
    st.warning("No data in this range (the logger has gaps of up to 48 h).")
    st.stop()

# keep plots responsive: aggregate to at most ~4000 points per trace
span_min = (t1 - t0).total_seconds() / 60
rule = None if span_min <= 4000 else f"{int(span_min // 4000) + 1}min"
plot = win.resample(rule).mean() if rule else win
alarm_pts = al[al]
st.caption(f"{len(win):,} minutes shown{' (averaged to ' + rule + ' for display)' if rule else ''} · "
           f"{len(alarm_pts):,} minutes flagged abnormal by {MODEL_LABEL.get(model, model)}")

fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, vertical_spacing=0.03)
for i, s in enumerate(chosen, start=1):
    fig.add_trace(go.Scattergl(x=plot.index, y=plot[s], name=human_sensor(s), connectgaps=False,
                               line=dict(color=COLORS[(i - 1) % 8], width=1.4)),
                  row=i, col=1)
    if len(alarm_pts):
        y = win.loc[alarm_pts.index, s]
        fig.add_trace(go.Scattergl(x=y.index, y=y, mode="markers", name="abnormal" if i == 1 else None,
                                   showlegend=(i == 1), marker=dict(color="#e34948", size=4)), row=i, col=1)
    fig.update_yaxes(title_text=human_sensor(s), row=i, col=1, title_font=dict(size=10))
    shade_failures(fig, t0, t1, row=i, col=1)
style_fig(fig, height=max(320, 170 * len(chosen)))
st.plotly_chart(fig, width="stretch")
legend_note()
chart_note("Each row is one selected sensor over time. Red bands are reported failure intervals; amber bands are the preceding two-hour warning horizon; red dots are sustained alarms from the selected model.", "Compare operating patterns with documented intervals and investigate whether unusual behaviour appears before or only during a report.", "A visible change is not proof that the sensor caused a failure; breaks in a line are missing data.")

st.subheader("Selected-window summary")
summ = win.describe().T[["mean", "std", "min", "max"]]
ref = df.loc[: CFG["split"]["train_end"], chosen]
summ["train mean"] = ref.mean()
summ["shift (σ of train)"] = (summ["mean"] - ref.mean()) / ref.std().replace(0, 1)
st.dataframe(summ.round(3), width="stretch")
st.caption("“Shift (σ of train)” compares the selected-window mean with the training-period distribution. It is descriptive context, not a drift-detector decision.")
