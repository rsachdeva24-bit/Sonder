"""Page 4: Data/covariate drift monitoring."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (CFG, COLORS, MODEL_LABEL, R, STRAT_LABEL, chart_note, csv, js, legend_note, minute_data, page_intro, page_setup,
                    pill, shade_failures, style_fig)

page_setup("Data Drift", "🌊")
page_intro("Data-drift monitoring", "Investigate historical distribution-change indicators in sensors and model scores. These indicators support reliability monitoring; they are neither failure predictions nor direct proof of concept drift.")
st.markdown("ADWIN and Page-Hinkley (River) watch **hourly, standardised** sensor means and the hourly mean "
            "anomaly score of the deployed model. A drift alarm means *a monitored distribution or score changed* — "
            "it is a model-reliability signal, **not** a failure prediction or proof of concept drift. Concept drift "
            "would require evidence that the input-to-failure relationship changed; sparse, delayed maintenance labels "
            "do not establish that directly here.")

sig = pd.read_parquet(R / "drift_signals.parquet")
dev = csv("drift_events_offline.csv", parse_dates=["timestamp"])

last_week = dev[dev["timestamp"] >= dev["timestamp"].max() - pd.Timedelta(days=7)] if len(dev) else dev
c = st.columns(4)
c[0].metric("ADWIN detections", int((dev["detector"] == "ADWIN").sum()))
c[1].metric("Page-Hinkley detections", int((dev["detector"] == "PageHinkley").sum()))
c[2].metric("Signals monitored", sig.shape[1])
c[3].metric("Detections in final week", len(last_week))
status = "DETECTIONS RECORDED" if len(last_week) else "NO DETECTIONS RECORDED"
st.markdown("Drift status at the end of the historical dataset: " + pill(status, "warn" if len(last_week) else "ok"),
            unsafe_allow_html=True)

st.subheader("Timeline of detected drift events")
signals = list(sig.columns)
fig = go.Figure()
for det, col, sym, off in (("ADWIN", COLORS[0], "circle", 0.15), ("PageHinkley", COLORS[1], "diamond", -0.15)):
    d = dev[dev["detector"] == det]
    fig.add_trace(go.Scatter(x=d["timestamp"], y=d["signal"].map(signals.index) + off, mode="markers", name=det,
                             marker=dict(color=col, symbol=sym, size=8, line=dict(width=1, color="#0b1118")),
                             customdata=d[["signal", "value"]], hovertemplate="%{x}<br>%{customdata[0]} z=%{customdata[1]:.2f}"))
fig.update_yaxes(tickvals=list(range(len(signals))), ticktext=signals)
shade_failures(fig)
st.plotly_chart(style_fig(fig, 360), width="stretch")
legend_note()
chart_note("Each marker is one ADWIN (circle) or Page-Hinkley (diamond) detection on an hourly monitored signal. Vertical bands provide failure and warning context.", "It shows when distribution-change detectors fired and on which signal.", "A marker need not coincide with a failure and does not prove a harmful operational shift.")

st.subheader("ADWIN and Page-Hinkley results per signal")
s = st.selectbox("Signal", signals, index=signals.index("model_score") if "model_score" in signals else 0)
fig = go.Figure(go.Scatter(x=sig.index, y=sig[s], line=dict(color="#8b9bb0", width=1), name=f"{s} (hourly z)"))
for det, col in (("ADWIN", COLORS[0]), ("PageHinkley", COLORS[1])):
    for i, tsd in enumerate(dev[(dev["detector"] == det) & (dev["signal"] == s)]["timestamp"]):
        fig.add_vline(x=tsd, line_color=col, line_width=1.5)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=col), name=f"{det} detection"))
shade_failures(fig)
st.plotly_chart(style_fig(fig, 320), width="stretch")
chart_note("The line is the selected hourly standardised signal; vertical lines are detector events on that same signal.", "It helps inspect the local context of a detection.", "Standardisation is relative to the training reference, not a physical unit.")

st.subheader("Sensor distribution comparisons")
ks = csv("ks_drift.csv", parse_dates=["window_start"])
if len(ks):
    piv = ks.pivot(index="sensor", columns="window_start", values="ks_stat")
    fig = px.imshow(piv, aspect="auto", color_continuous_scale=[[0,"#131c27"],[0.5,"#1f6f68"],[1,"#2dd4bf"]], labels=dict(color="KS statistic"))
    fig.update_xaxes(tickformat="%b %d")
    st.plotly_chart(style_fig(fig, 300, f"KS distance of each {CFG['drift']['ks_window_days']}-day window vs. the first "
                                        f"{CFG['drift']['ks_reference_days']} days"), width="stretch")
    chart_note("Rows are monitored sensors; columns are comparison-window starts; brighter cells have larger KS distance from the reference distribution.", "It summarizes distribution differences across time windows.", "A small p-value or non-zero KS distance alone does not establish an operationally important change.")
df = minute_data()
c1, c2, c3 = st.columns(3)
sensor = c1.selectbox("Compare distributions of", CFG["drift"]["monitor_sensors"])
p1 = c2.date_input("Period A", (pd.Timestamp("2020-02-01").date(), pd.Timestamp("2020-03-01").date()))
p2 = c3.date_input("Period B", (pd.Timestamp("2020-07-20").date(), pd.Timestamp("2020-08-20").date()))
if len(p1) == 2 and len(p2) == 2:
    a = df.loc[str(p1[0]):str(p1[1]), sensor]
    b = df.loc[str(p2[0]):str(p2[1]), sensor]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=a, name=f"A {p1[0]}→{p1[1]}", histnorm="probability density", opacity=0.6, marker_color=COLORS[0]))
    fig.add_trace(go.Histogram(x=b, name=f"B {p2[0]}→{p2[1]}", histnorm="probability density", opacity=0.6, marker_color=COLORS[1]))
    fig.update_layout(barmode="overlay")
    from scipy.stats import ks_2samp
    if len(a) and len(b):
        k = ks_2samp(a, b)
        st.caption(f"KS statistic {k.statistic:.3f} (p = {k.pvalue:.2g}) · mean {a.mean():.3f} → {b.mean():.3f}")
    st.plotly_chart(style_fig(fig, 300), width="stretch")
    chart_note("Overlaid normalized-density histograms compare the two selected historical periods; the caption reports the two-sample KS statistic.", "It lets you see both the estimated distribution shape and its numerical separation.")

st.subheader("Drift handling inside the adaptive stream simulation")
st.caption("The table logs historical replay decisions. Retrain/refit actions are constrained by detector agreement, cooldowns, and available information; a log entry is not a production deployment action.")
ac = csv("adaptive_comparison.csv")
opts = sorted({(r.base_model, r.strategy) for r in ac.itertuples()})
choice = st.selectbox("Run", opts, format_func=lambda o: f"{MODEL_LABEL.get(o[0], o[0])} · {STRAT_LABEL.get(o[1], o[1])}",
                      index=opts.index(("isolation_forest", "drift_retrain")) if ("isolation_forest", "drift_retrain") in opts else 0)
log = js(f"adapt_log_{choice[0]}_{choice[1]}.json") or []
if log:
    lg = pd.DataFrame(log)
    lg["timestamp"] = pd.to_datetime(lg["timestamp"])
    counts = lg["type"].value_counts().to_dict()
    st.markdown(" ".join(pill(f"{k}: {v}", "info") for k, v in counts.items()), unsafe_allow_html=True)
    act = lg[lg["type"] != "drift"]
    st.dataframe(act.drop(columns=[c for c in ("base_model", "strategy") if c in act]), hide_index=True,
                 width="stretch")
else:
    st.info("This run logged no drift or adaptation events.")
