"""
Shared UI helpers: dark SOC-style theme, KPI cards, badges, Plotly styling.
"""
from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config

T = config.THEME

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"], .stApp {{
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}}
.stApp {{
  background: radial-gradient(1200px 600px at 85% -10%, #0F2238 0%, {T['bg']} 55%) fixed;
  color: {T['text']};
}}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px; }}

/* sidebar */
section[data-testid="stSidebar"] {{
  background: #070D18; border-right: 1px solid {T['border']};
}}
section[data-testid="stSidebar"] * {{ font-size: 0.92rem; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
  border-radius: 8px; margin: 1px 6px; color: {T['muted']};
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background: #0D1829; color: {T['text']}; }}
section[data-testid="stSidebar"] a[aria-current="page"] {{
  background: linear-gradient(90deg, rgba(34,211,238,.16), rgba(34,211,238,.02));
  color: {T['cyan']}; border-left: 2px solid {T['cyan']};
}}

/* panels (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: {T['panel']}; border: 1px solid {T['border']} !important; border-radius: 12px;
}}

/* headings */
h1, h2, h3 {{ letter-spacing: -0.01em; color: {T['text']}; }}
h1 {{ font-size: 1.7rem !important; font-weight: 700 !important; }}
h3 {{ font-size: 1.02rem !important; font-weight: 600 !important; }}
.page-title {{ display:flex; align-items:baseline; gap:14px; margin-bottom:.2rem; }}
.page-title h1 {{ margin:0; padding:0; }}
.page-sub {{ color:{T['muted']}; font-size:.9rem; margin-bottom:1.1rem; }}

/* KPI cards */
.kpi {{
  background: linear-gradient(180deg, {T['panel']} 0%, {T['panel_alt']} 100%);
  border: 1px solid {T['border']}; border-radius: 12px; padding: 14px 16px; height: 100%;
  position: relative; overflow: hidden;
}}
.kpi::before {{ content:''; position:absolute; left:0; top:0; bottom:0; width:3px; background: var(--accent); }}
.kpi .label {{ color:{T['muted']}; font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; font-weight:600; }}
.kpi .value {{ font-family:'JetBrains Mono', monospace; font-size:1.85rem; font-weight:700; color:{T['text']}; line-height:1.25; }}
.kpi .sub {{ color:{T['muted']}; font-size:.76rem; min-height:1em; }}

/* badges / status dots */
.badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:600;
          border:1px solid var(--c); color:var(--c); background: color-mix(in srgb, var(--c) 12%, transparent); }}
.dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; background:var(--c);
        box-shadow:0 0 6px var(--c); }}
.sim-banner {{ border:1px dashed {T['amber']}; color:{T['amber']}; background:rgba(245,158,11,.07);
               padding:8px 12px; border-radius:8px; font-size:.82rem; margin-bottom:.8rem; }}
.info-banner {{ border:1px solid {T['cyan_dim']}; color:{T['cyan']}; background:rgba(34,211,238,.06);
                padding:8px 12px; border-radius:8px; font-size:.82rem; margin-bottom:.8rem; }}
.tl-item {{ border-left:2px solid {T['border']}; padding:2px 0 10px 14px; margin-left:6px; position:relative; }}
.tl-item::before {{ content:''; position:absolute; left:-6px; top:5px; width:10px; height:10px; border-radius:50%;
                    background: var(--c); box-shadow:0 0 6px var(--c); }}
.tl-item .t {{ font-family:'JetBrains Mono', monospace; font-size:.72rem; color:{T['muted']}; }}
.tl-item .c {{ font-weight:600; font-size:.9rem; }}
.mono {{ font-family:'JetBrains Mono', monospace; }}

/* buttons */
.stButton > button, .stDownloadButton > button {{
  background: #0D1829; color: {T['text']}; border: 1px solid {T['border']}; border-radius: 8px; font-weight:500;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {T['cyan']}; color: {T['cyan']}; }}
.stButton > button[kind="primary"] {{ background: {T['cyan_dim']}; border-color: {T['cyan']}; color:#fff; }}
.stButton > button[kind="primary"]:hover {{ background: {T['cyan']}; color:#04121A; }}

/* disabled buttons must look disabled */
.stButton > button:disabled, .stDownloadButton > button:disabled {{ opacity:.35; cursor:not-allowed; filter:grayscale(.6); }}

/* inputs & tabs */
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stTextArea textarea {{
  background:#0B1424 !important; border-color:{T['border']} !important; }}
button[data-baseweb="tab"] {{ color:{T['muted']}; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:{T['cyan']}; }}
div[data-baseweb="tab-highlight"] {{ background-color:{T['cyan']} !important; }}
[data-testid="stMetric"] {{ background:{T['panel']}; border:1px solid {T['border']}; border-radius:10px; padding:10px 14px; }}
[data-testid="stDataFrame"] {{ border:1px solid {T['border']}; border-radius:10px; }}
hr {{ border-color:{T['border']}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    st.markdown(f'<div class="page-title"><h1>{html.escape(title)}</h1></div>'
                f'<div class="page-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", accent: str = "cyan") -> str:
    color = T.get(accent, accent)
    return (f'<div class="kpi" style="--accent:{color}"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(str(value))}</div><div class="sub">{html.escape(sub)}</div></div>')


def kpi_row(items: list[tuple], per_row: int = 5) -> None:
    for i in range(0, len(items), per_row):
        chunk = items[i:i + per_row]
        cols = st.columns(per_row)
        for col, it in zip(cols, chunk):
            with col:
                st.markdown(kpi(*it), unsafe_allow_html=True)
        st.write("")


def badge(text: str, color: str = "cyan") -> str:
    c = T.get(color, color)
    return f'<span class="badge" style="--c:{c}">{html.escape(str(text))}</span>'


STATUS_COLOR = {"New": "cyan", "Under Review": "amber", "Verified": "#A78BFA", "Assigned": "#60A5FA",
                "Resolved": "green", "False Positive": "muted"}


def status_badge(status: str) -> str:
    return badge(status, STATUS_COLOR.get(status, "cyan"))


def severity_badge(sev: str) -> str:
    return badge(sev, config.SEVERITY_COLORS.get(sev, T["muted"]))


CAM_COLOR = {"online": "green", "connecting": "amber", "reconnecting": "amber",
             "error": "red", "stopped": "muted"}


def cam_status(status: str) -> str:
    c = T.get(CAM_COLOR.get(status, "muted"), T["muted"])
    return f'<span class="dot" style="--c:{c}"></span>{html.escape(status.capitalize())}'


def sim_banner(text: str = "SIMULATED / SYNTHETIC DATA - for demonstration only") -> None:
    st.markdown(f'<div class="sim-banner">⚠ {html.escape(text)}</div>', unsafe_allow_html=True)


def info_banner(text: str) -> None:
    st.markdown(f'<div class="info-banner">{html.escape(text)}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=T["text"], size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorway=[T["cyan"], "#60A5FA", "#A78BFA", T["amber"], T["red"], T["green"]],
    )
    fig.update_xaxes(gridcolor="#16243B", zerolinecolor="#16243B", linecolor=T["border"])
    fig.update_yaxes(gridcolor="#16243B", zerolinecolor="#16243B", linecolor=T["border"])
    return fig


def plot(fig: go.Figure, height: int = 300, key: Optional[str] = None) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch", key=key, config={"displayModeBar": False})


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def empty_state(text: str) -> None:
    st.markdown(f'<div style="color:{T["muted"]};padding:18px;text-align:center;border:1px dashed {T["border"]};'
                f'border-radius:10px">{html.escape(text)}</div>', unsafe_allow_html=True)


def operator() -> str:
    return (st.session_state.get("operator") or "Operator-1").strip()


def sources() -> tuple[str, ...]:
    return ("live", "demo") if st.session_state.get("include_demo", True) else ("live",)
