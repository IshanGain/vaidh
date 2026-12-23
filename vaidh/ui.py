"""Animated, interactive Plotly charts and styling for the Vaidh app."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

COLORS = ["#3b82f6", "#d4a853", "#10b981", "#8b5cf6"]
DECISIONS = {"supported": "#10b981", "unsupported": "#ef4444", "needs_review": "#d4a853"}

CSS = """<style>
@keyframes grow-x { from { transform: scaleX(0) } }
@keyframes grow-y { from { transform: scaleY(0) } }
@keyframes appear { from { opacity: 0; transform: scale(.6) } }
[class*="st-key-h_"] .barlayer .point path { transform-box: fill-box; transform-origin: left; animation: grow-x .8s ease-out }
[class*="st-key-v_"] .barlayer .point path { transform-box: fill-box; transform-origin: bottom; animation: grow-y .8s ease-out }
[class*="st-key-c_"] .pielayer, [class*="st-key-c_"] .heatmaplayer, [class*="st-key-c_"] .polarlayer .scatterlayer { transform-origin: center; animation: appear .7s ease-out }
[data-testid="stMetric"] { background: rgba(148,163,184,.08); border: 1px solid rgba(148,163,184,.25);
  border-radius: 12px; padding: .9rem 1.1rem; transition: transform .2s, box-shadow .2s }
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(15,23,42,.12) }
.stButton button { border-radius: 8px; font-weight: 600; transition: transform .15s }
.stButton button:hover { transform: translateY(-1px) }
[data-testid="stExpander"] details { border-radius: 10px }
.stTabs [data-baseweb="tab"], .stTabs [role="tab"] { font-weight: 600; padding-left: .25rem; padding-right: .25rem }
[data-testid="stSidebar"] { border-right: 1px solid rgba(148,163,184,.25) }
@keyframes rise { from { opacity: 0; transform: translateY(8px) } }
[data-testid="stMetric"], [data-testid="stExpander"] { animation: rise .4s ease-out }
@keyframes draw { from { width: 0 } }
@keyframes sweep { from { background-size: 0 100% } }
[role="tabpanel"] { animation: rise .45s ease-out }
[data-testid="stHeading"] h3::after { content: ""; display: block; width: 56px; height: 3px; margin-top: .4rem;
  border-radius: 3px; background: linear-gradient(90deg, #2563eb, #60a5fa); animation: draw .7s ease-out }
.evidence-box mark { background: linear-gradient(rgba(212,168,83,.35), rgba(212,168,83,.35)) left / 100% 100% no-repeat;
  animation: sweep .9s ease-out }
[data-testid="stExpander"] details, [data-testid="stDataFrame"] { transition: box-shadow .25s }
[data-testid="stExpander"] details:hover, [data-testid="stDataFrame"]:hover { box-shadow: 0 6px 18px rgba(15,23,42,.1) }
@media (prefers-reduced-motion: reduce) { * { animation: none !important } }
</style>"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def _show(fig, key, height, box=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.15, title=None), hoverlabel=dict(font_size=13))
    with (box or st).container(key=key):
        st.plotly_chart(fig, use_container_width=True, key=f"plot_{key}")


def hbar(df, x, y, key, box=None):
    fig = px.bar(df, x=x, y=y, orientation="h", text=x, color_discrete_sequence=COLORS)
    fig.update_yaxes(categoryorder="total ascending", title=None)
    _show(fig, f"h_{key}", max(220, 34 * len(df)), box)


def gbar(df, x, y, group, key, log=False):
    fig = px.bar(df, x=x, y=y, color=group, barmode="group", log_y=log,
                 text_auto=".3~g", color_discrete_sequence=COLORS)
    if "Score" in y:
        fig.update_yaxes(range=[0, 1.08])
    fig.update_xaxes(title=None)
    _show(fig, f"v_{key}", 320)


def heat(df, key):
    grid = df.pivot(index="Query", columns="Ranking", values="MRR@5")
    fig = px.imshow(grid, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale="Blues", aspect="auto")
    _show(fig, f"c_{key}", 340)


def donut(df, key):
    fig = px.pie(df, names="Decision", values="Count", hole=.6, color="Decision", color_discrete_map=DECISIONS)
    fig.update_traces(textinfo="label+value")
    _show(fig, f"c_{key}", 300)


def f1_views(df, order, key="f1"):
    bars, radar = st.tabs(["Bars", "Radar"])
    with bars:
        fig = px.bar(df, x="F1", y="Role", color="Model", barmode="group", orientation="h",
                     color_discrete_map={"Initial": "#64748b", "Fine-Tuned": "#3b82f6"})
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], title=None)
        _show(fig, f"h_{key}", 480)
    with radar:
        fig = go.Figure()
        for model, g in df.groupby("Model"):
            v = g.set_index("Role").reindex(order)["F1"].tolist()
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=order + order[:1], name=model, fill="toself",
                                          line_color="#3b82f6" if model == "Fine-Tuned" else "#64748b"))
        fig.update_polars(radialaxis_range=[0, 1])
        _show(fig, f"c_{key}_radar", 480)


def header(client):
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:.75rem;"
        "padding-bottom:.9rem;margin-bottom:1rem;border-bottom:1px solid rgba(148,163,184,.3)'>"
        "<div><div class='vaidh-title'>Vaidh</div><div class='vaidh-subtitle'>"
        "Document review, legal search and verification</div></div>"
        f"<div class='status-pill'>Active matter: Client {client}</div></div>",
        unsafe_allow_html=True)


def _tone(value):
    v = str(value).lower()
    for words, color in ((("unsupported", "disagree", "conflict", "mismatch", "differ"), "239,68,68"),
                         (("needs_review", "needs review", "missing"), "212,168,83"),
                         (("supported", "agree", "match", "consistent"), "16,185,129")):
        if any(w in v for w in words):
            return f"background-color: rgba({color},.18)"
    return ""


def table(rows, **kwargs):
    """Dataframe with decision and comparison cells color-coded."""
    df = pd.DataFrame(rows)
    st.dataframe(df.style.map(_tone, subset=df.columns.difference(["Reason"])), **kwargs)