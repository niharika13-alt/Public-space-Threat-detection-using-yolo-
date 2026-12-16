"""Page 1 - Overview (command-center summary)."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import analytics_engine as an
from src import database as db


def render(svc: Services) -> None:
    theme.page_header("Overview", "Real-time command-center summary computed from the incident database")
    src = theme.sources()
    pl = svc.pipeline
    running = pl.running_ids()
    k = an.kpis(sources=src, active_cameras=len(running), system_fps=pl.system_fps())

    demo_n = an.demo_counts()["demo_incidents"]
    if demo_n and "demo" in src:
        theme.sim_banner(f"{demo_n} SYNTHETIC demo incidents are included in these figures. "
                         "Hide them with the sidebar toggle or remove them in System Settings.")
    if k["total_incidents"] == 0 and not running:
        theme.info_banner("No data yet. Start a camera (Live Monitoring) or load demo data below.")

    fp = "n/a" if k["false_positive_rate"] is None else f"{k['false_positive_rate']:.0%}"
    theme.kpi_row([
        ("Total cameras", k["total_cameras"], "registered", "cyan"),
        ("Active cameras", k["active_cameras"], "streaming now", "green" if k["active_cameras"] else "muted"),
        ("Events detected", k["events_detected"], "verification decisions", "cyan"),
        ("Verified incidents", k["verified_incidents"], f"of {k['total_incidents']} total", "red"),
        ("False-positive rate", fp, f"{k['false_positives']} of {k['decided']} reviewed", "amber"),
        ("Avg verification time", an.fmt_duration(k["avg_verification_s"]), "detection → verified", "cyan"),
        ("Review queue", k["review_pending"], "awaiting human review", "amber" if k["review_pending"] else "muted"),
        ("System FPS", f"{k['system_fps']:.1f}", "sum of camera analysis rates", "green"),
    ], per_row=4)

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("### Incident distribution")
        dist = an.incident_distribution(sources=src)
        if dist.empty:
            theme.empty_state("No incidents recorded yet.")
        else:
            fig = px.pie(dist, names="category", values="incidents", hole=0.62)
            fig.update_traces(textinfo="value", marker=dict(line=dict(color=config.THEME["bg"], width=2)))
            theme.plot(fig, 300, key="ov_dist")
    with c2, st.container(border=True):
        st.markdown("### Camera-wise activity")
        cams = an.camera_activity(sources=src)
        if cams.empty or cams["incidents"].sum() == 0:
            theme.empty_state("No camera has produced incidents yet.")
        else:
            fig = px.bar(cams, x="camera_id", y="incidents", hover_data=["name"])
            theme.plot(fig, 300, key="ov_cam")

    c3, c4 = st.columns([1, 2])
    with c3, st.container(border=True):
        st.markdown("### Recent incident timeline")
        tl = an.recent_timeline(8, src)
        if tl.empty:
            theme.empty_state("Timeline is empty.")
        for _, r in tl.iterrows():
            col = config.SEVERITY_COLORS.get(r["severity"], config.THEME["cyan"])
            st.markdown(f'<div class="tl-item" style="--c:{col}"><div class="t">{r["detected_at"].replace("T", " ")} · '
                        f'{r["camera_id"]} · {r["id"]}</div><div class="c">{r["category"]}</div>'
                        f'{theme.status_badge(r["status"])} {theme.severity_badge(r["severity"])}</div>',
                        unsafe_allow_html=True)
    with c4, st.container(border=True):
        st.markdown("### Incidents per day (last 7 days)")
        daily = an.incidents_by_day(7, src)
        fig = px.area(daily, x="day", y="incidents", markers=True)
        fig.update_traces(line_color=config.THEME["cyan"], fillcolor="rgba(34,211,238,.12)")
        theme.plot(fig, 330, key="ov_daily")

    with st.container(border=True):
        st.markdown("### Quick actions")
        a, b, c, d = st.columns(4)
        if a.button("▶ Start all enabled cameras", width="stretch"):
            pl.start_enabled()
            st.toast("Cameras starting…")
            st.rerun()
        if b.button("■ Stop all cameras", width="stretch"):
            pl.stop_all()
            st.rerun()
        if c.button("Load synthetic demo data", width="stretch"):
            from src.demo_data import seed_demo_incidents
            with st.spinner("Generating synthetic incidents…"):
                n = seed_demo_incidents()
            st.toast(f"Created {n} SYNTHETIC demo incidents")
            st.rerun()
        if d.button("Remove demo data", width="stretch"):
            st.toast(f"Removed {db.wipe_demo_data()} demo incidents")
            st.rerun()
