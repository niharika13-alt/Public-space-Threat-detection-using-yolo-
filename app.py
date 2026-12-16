"""
SENTINEL AI - Intelligent Public Safety Monitoring & Response System
Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

import config

st.set_page_config(page_title=f"{config.APP_NAME} · Command Center", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

from dashboard import (analytics, cameras, evidence, incidents, live_monitoring, overview,  # noqa: E402
                       reports, response_center, settings, theme, upload_analysis)
from dashboard.context import get_services  # noqa: E402

theme.inject_css()
svc = get_services()


def _page(module, title: str, icon: str, path: str, default: bool = False):
    return st.Page(lambda: module.render(svc), title=title, icon=icon, url_path=path, default=default)


pages = [
    _page(overview, "Overview", ":material/dashboard:", "overview", True),
    _page(live_monitoring, "Live Monitoring", ":material/videocam:", "live"),
    _page(upload_analysis, "Upload Analysis", ":material/upload_file:", "upload"),
    _page(cameras, "Camera Management", ":material/photo_camera:", "cameras"),
    _page(analytics, "AI Detection Analytics", ":material/query_stats:", "detection-analytics"),
    _page(incidents, "Incident Management", ":material/crisis_alert:", "incidents"),
    _page(evidence, "Evidence Gallery", ":material/photo_library:", "evidence"),
    _page(response_center, "Response Center", ":material/emergency_share:", "response"),
    _page(reports, "Historical Reports", ":material/summarize:", "reports"),
    _page(settings, "System Settings", ":material/settings:", "settings"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown(f"""
    <div style="padding:6px 4px 14px">
      <div style="font-size:1.35rem;font-weight:700;letter-spacing:.04em;color:{config.THEME['cyan']}">🛡 {config.APP_NAME}</div>
      <div style="font-size:.72rem;color:{config.THEME['muted']}">{config.APP_TAGLINE}</div>
    </div>""", unsafe_allow_html=True)
    st.text_input("Operator name", value="Operator-1", key="operator",
                  help="Recorded in the audit trail for every action you take")
    st.toggle("Include demo data", value=True, key="include_demo",
              help="Show SYNTHETIC demo incidents in charts and tables")
    run = svc.pipeline.running_ids()
    ds = svc.pipeline.detector_status()
    dot = config.THEME["green"] if run else config.THEME["muted"]
    st.markdown(
        f'<div style="font-size:.8rem;color:{config.THEME["muted"]};margin-top:6px">'
        f'<span class="dot" style="--c:{dot}"></span>{len(run)} camera(s) streaming<br>'
        f'Model: <b>{ds["model"]}</b> · Dispatch: <b style="color:{config.THEME["amber"]}">SIMULATED</b></div>',
        unsafe_allow_html=True)

nav.run()
