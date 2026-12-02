"""Shared loaders and styling for the Sonder dashboard. Everything shown comes from
files written by train.py; when a file is missing the page says so instead of faking it."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config, load_json  # noqa: E402

CFG = load_config()
R = Path(CFG["paths"]["results"])
PROC = Path(CFG["paths"]["processed"])
MODELS = Path(CFG["paths"]["models"])

# Series colours stepped for a dark surface (fixed order, never cycled)
COLORS = ["#2dd4bf", "#f59e0b", "#60a5fa", "#f472b6", "#a78bfa", "#4ade80", "#fb923c", "#f87171"]
FAIL = "rgba(248,113,113,0.20)"
WARN = "rgba(245,158,11,0.16)"
INK, INK2, GRID, PANEL = "#e6edf3", "#8b9bb0", "rgba(139,155,176,0.14)", "#131c27"
STRAT_LABEL = {"static": "Static", "drift_monitor": "Drift monitor only", "drift_recalibrate": "Drift → recalibrate",
               "drift_retrain": "Drift → retrain", "periodic_retrain": "Periodic retrain",
               "rf_static": "RF static", "rf_adaptive": "RF adaptive (label-delayed)"}
MODEL_LABEL = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder",
               "lstm_autoencoder": "LSTM Autoencoder", "random_forest": "Random Forest",
               "logistic_regression": "Logistic Regression"}

SENSOR_LABEL = {
    "TP2": "TP2 signal", "TP3": "TP3 signal", "H1": "H1 signal",
    "DV_pressure": "DV pressure signal", "Reservoirs": "Reservoirs signal", "Oil_temperature": "Oil temperature",
    "Motor_current": "Motor current", "COMP": "Compressor state", "DV_eletric": "DV electrical state",
    "Towers": "Tower state", "MPG": "MPG state", "LPS": "LPS state",
    "Pressure_switch": "Pressure-switch state", "Oil_level": "Oil-level state", "Caudal_impulses": "Flow impulses",
}

CSS = """
<style>
:root { --dg-bg:#0d141c; --dg-panel:#151f2b; --dg-panel2:#192633; --dg-line:#293746; --dg-ink:#e5edf5;
        --dg-ink2:#a0afbf; --dg-teal:#2ccab8; --dg-amber:#f2ab38; --dg-red:#f87171; --dg-green:#4ade80; }
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, span, div { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.stApp { background:
    radial-gradient(1200px 500px at 85% -10%, rgba(45,212,191,0.07), transparent 60%),
    radial-gradient(900px 400px at -10% 10%, rgba(96,165,250,0.06), transparent 60%),
    linear-gradient(rgba(139,155,176,0.035) 1px, transparent 1px) 0 0 / 100% 32px,
    var(--dg-bg); }
.block-container { padding: 1.8rem 2.1rem 3rem; max-width: 1440px; }
h1 { font-size: clamp(2.2rem, 3vw, 2.75rem) !important; font-weight: 720 !important; letter-spacing: -0.035em; padding-bottom: 0.15rem !important; color: var(--dg-ink) !important; }
h2, h3, h4 { font-weight: 600 !important; letter-spacing: -0.01em; color: var(--dg-ink) !important; }
h2 { font-size: 1.55rem !important; margin-top: 1.8rem !important; }
h3 { border-left: 3px solid var(--dg-teal); padding-left: 0.6rem !important; }
hr { border-color: var(--dg-line) !important; }
code { font-family: 'IBM Plex Mono', monospace !important; }

/* Metric cards: control-panel readouts */
div[data-testid="stMetric"] { background: linear-gradient(180deg, var(--dg-panel2), var(--dg-panel));
  border: 1px solid var(--dg-line); border-radius: 12px; padding: 14px 18px; position: relative; overflow: hidden;
  box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px rgba(0,0,0,0.25); }
div[data-testid="stMetric"]::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, var(--dg-teal), rgba(45,212,191,0.15)); }
div[data-testid="stMetricLabel"] p { color: var(--dg-ink2) !important; font-size: 0.78rem !important;
  text-transform: uppercase; letter-spacing: 0.06em; }
div[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace !important; font-weight: 600; color: var(--dg-ink); }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #111b25, #0d141c) !important;
  border-right: 1px solid var(--dg-line); }
section[data-testid="stSidebar"] > div { min-width: 220px; }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] { border-radius: 8px; margin: 2px 6px; }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(45,212,191,0.12); box-shadow: inset 2px 0 0 var(--dg-teal); }
.dg-brand { padding: 8px 7px 15px; border-bottom:1px solid var(--dg-line); margin-bottom:10px; }
.dg-brand-name { font-weight:750; font-size:1.35rem; letter-spacing:-0.04em; color:var(--dg-ink); line-height:1.1; }
.dg-brand-sub { font-size:0.72rem; color:var(--dg-ink2); }
.dg-nav-group { color:var(--dg-ink2); font-size:.67rem; letter-spacing:.12em; text-transform:uppercase; font-weight:700; padding:12px 12px 3px; }
.dg-status { margin-top: 6px; padding: 10px 12px; border:1px solid var(--dg-line); border-radius:10px;
  background: var(--dg-panel); font-size:0.78rem; color:var(--dg-ink2); line-height:1.6; }
.dg-status b { color: var(--dg-ink); font-family:'IBM Plex Mono', monospace; font-weight:500; }
.dg-live { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--dg-green);
  box-shadow:0 0 0 0 rgba(74,222,128,0.6); animation: dgpulse 2.2s infinite; margin-right:6px; vertical-align:middle; }
@keyframes dgpulse { 0%{box-shadow:0 0 0 0 rgba(74,222,128,0.55);} 70%{box-shadow:0 0 0 7px rgba(74,222,128,0);} 100%{box-shadow:0 0 0 0 rgba(74,222,128,0);} }
@media (prefers-reduced-motion: reduce) { .dg-live { animation: none; } }

/* Page eyebrow */
.dg-eyebrow { font-family:'IBM Plex Mono', monospace; font-size:0.72rem; letter-spacing:0.14em; text-transform:uppercase;
  color: var(--dg-teal); margin-bottom: -0.4rem; }

/* Charts, tables, inputs sit on panels */
div[data-testid="stPlotlyChart"], div[data-testid="stGraphVizChart"] { background: var(--dg-panel);
  border: 1px solid var(--dg-line); border-radius: 12px; padding: 8px 10px; }
div[data-testid="stDataFrame"] { border: 1px solid var(--dg-line); border-radius: 12px; overflow: hidden; }
div[data-testid="stVegaLiteChart"] { background: var(--dg-panel); border:1px solid var(--dg-line); border-radius:12px; padding:8px; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background: var(--dg-panel) !important; border-color: var(--dg-line) !important; }
div[data-testid="stAlert"] { border-radius: 10px; }
button[kind="secondary"] { border-radius: 8px; }

.dg-pill {display:inline-block; padding:3px 11px; border-radius:999px; font-weight:600; font-size:0.8rem;
  margin: 2px 4px 2px 0; border: 1px solid transparent; font-family:'IBM Plex Sans', sans-serif;}
.dg-ok {background:rgba(74,222,128,0.12); color:#86efac; border-color:rgba(74,222,128,0.3);}
.dg-warn {background:rgba(245,158,11,0.12); color:#fcd34d; border-color:rgba(245,158,11,0.3);}
.dg-bad {background:rgba(248,113,113,0.13); color:#fca5a5; border-color:rgba(248,113,113,0.35);}
.dg-info {background:rgba(45,212,191,0.10); color:#99f6e4; border-color:rgba(45,212,191,0.28);}
.dg-note {font-size:0.82rem; color: var(--dg-ink2);}
.dg-intro { max-width: 900px; margin: -0.15rem 0 1.15rem; font-size:1rem; color:var(--dg-ink2); line-height:1.55; }
.dg-chart-note { border-left:2px solid var(--dg-line); padding:7px 11px; margin:-2px 0 17px; color:var(--dg-ink2); font-size:.84rem; line-height:1.45; }
.dg-chart-note b {color:var(--dg-ink); font-weight:600;}
.dg-context { padding:10px 13px; background:rgba(44,202,184,.07); border:1px solid rgba(44,202,184,.18); border-radius:9px; color:var(--dg-ink2); font-size:.86rem; }
@media (max-width: 800px) { .block-container {padding:1.2rem 1rem 2rem;} h1 {font-size:2rem !important;} }
</style>
"""

PAGE_EYEBROW = {"Overview": "01 · Overview", "Sensor Monitoring": "02 · Live signals",
                "Failure Prediction": "03 · Machine health", "Data Drift": "04 · Drift monitor",
                "Model Comparison": "05 · Evaluation", "Explainability": "06 · Explainability",
                "Research Results": "07 · Findings"}


def page_setup(title: str, icon: str = "🛡️") -> None:
    st.set_page_config(page_title=f"Sonder · {title}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if title in PAGE_EYEBROW:
        st.markdown(f'<div class="dg-eyebrow">{PAGE_EYEBROW[title]}</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="dg-brand"><div class="dg-brand-name">Sonder</div>'
        '<div class="dg-brand-sub">Industrial ML research workspace</div></div>'
        '<div class="dg-nav-group">Explore</div><div class="dg-nav-group">Investigate</div>'
        '<div class="dg-nav-group">Conclude</div>', unsafe_allow_html=True)
    if not (R / "run_info.json").exists():
        st.error("No experiment results found. Run `python train.py` first.")
        st.stop()
    try:
        run = load_json(R / "run_info.json")
        st.sidebar.markdown(
            '<div class="dg-status"><span class="dg-live"></span>Saved artifacts available<br>'
            'Asset: <b>MetroPT-3 APU</b><br>'
            f'Last run: <b>{run["completed"][:16].replace("T", " ")}</b><br>'
            f'Runtime: <b>{run["timings_seconds"]["total"] / 60:.1f} min CPU</b></div>', unsafe_allow_html=True)
    except Exception:  # status card is cosmetic; never block a page on it
        pass


def pill(text: str, kind: str = "info") -> str:
    return f'<span class="dg-pill dg-{kind}">{text}</span>'


def page_intro(title: str, description: str) -> None:
    """Consistent page opening: heading plus purpose, never a decorative hero."""
    st.title(title)
    st.markdown(f'<div class="dg-intro">{description}</div>', unsafe_allow_html=True)


def chart_note(read: str, tells: str, limit: str | None = None) -> None:
    text = f"<b>How to read:</b> {read} &nbsp; <b>What it tells us:</b> {tells}"
    if limit:
        text += f" &nbsp; <b>Limit:</b> {limit}"
    st.markdown(f'<div class="dg-chart-note">{text}</div>', unsafe_allow_html=True)


def human_sensor(sensor: str) -> str:
    return SENSOR_LABEL.get(sensor, sensor)


@st.cache_data(show_spinner=False)
def failures() -> pd.DataFrame:
    f = pd.DataFrame(CFG["failures"])
    f["start"], f["end"] = pd.to_datetime(f["start"]), pd.to_datetime(f["end"])
    return f


@st.cache_data(show_spinner="Loading sensor data…")
def minute_data() -> pd.DataFrame:
    return pd.read_parquet(PROC / "minute_data.parquet")


@st.cache_data(show_spinner="Loading features…")
def features() -> pd.DataFrame:
    """Engineered features. Rebuilt from the 1-min data (same deterministic code as training)
    when features.parquet is not shipped, which keeps the download small."""
    p = PROC / "features.parquet"
    if p.exists():
        return pd.read_parquet(p)
    from src.feature_engineering import build_features
    fe = CFG["features"]
    return build_features(minute_data(), CFG["dataset"]["analog_sensors"], CFG["dataset"]["digital_sensors"],
                          fe["rolling_windows"], fe["rolling_stats"], fe["diff_sensors"])


@st.cache_data(show_spinner=False)
def static_scores() -> pd.DataFrame:
    return pd.read_parquet(R / "static_scores.parquet")


@st.cache_data(show_spinner=False)
def stream_scores() -> pd.DataFrame:
    return pd.read_parquet(R / "stream_scores.parquet")


@st.cache_data(show_spinner=False)
def csv(name: str, **kw) -> pd.DataFrame:
    p = R / name
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def js(name: str):
    p = R / name
    return load_json(p) if p.exists() else None


def shade_failures(fig: go.Figure, t0=None, t1=None, row=None, col=None) -> go.Figure:
    H = pd.Timedelta(hours=CFG["labels"]["warning_horizon_hours"])
    for _, f in failures().iterrows():
        if t0 is not None and (f["end"] < t0 or f["start"] - H > t1):
            continue
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=f["start"] - H, x1=f["start"], fillcolor=WARN, line_width=0, layer="below", **kw)
        fig.add_vrect(x0=f["start"], x1=f["end"], fillcolor=FAIL, line_width=0, layer="below",
                      annotation_text=f"F{f['id']}", annotation_position="top left", **kw)
    return fig


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=44 if title else 18, b=10),
                      title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
                      hovermode="x unified", template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK2, size=12),
                      hoverlabel=dict(bgcolor="#172231", bordercolor="#223042", font=dict(color=INK)),
                      colorway=COLORS)
    fig.update_xaxes(showgrid=False, linecolor="#223042", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor="#223042", zeroline=False)
    return fig


def legend_note() -> None:
    st.markdown(
        '<div class="dg-note">🟥 reported failure interval · 🟨 2-hour early-warning window '
        '(failure reports from the UCI dataset page; the raw data is unlabeled)</div>',
        unsafe_allow_html=True)
