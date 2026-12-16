"""Page 8 - Historical Reports."""
from __future__ import annotations

from datetime import date

import plotly.express as px
import streamlit as st

from dashboard import theme
from dashboard.context import Services
from src import analytics_engine as an


def render(svc: Services) -> None:
    theme.page_header("Historical Reports", "Daily & weekly statistics · CSV and PDF export")
    src = theme.sources()
    c1, c2 = st.columns([1, 1])
    kind = c1.radio("Report type", ["daily", "weekly"], horizontal=True, format_func=str.capitalize)
    ref = c2.date_input("Reference date (period ends this day)", date.today(), max_value=date.today())
    start, end, title = an.period_bounds(kind, ref)
    st.markdown(f"#### {title}")
    k = an.kpis(start, end, src)
    fp = "n/a" if k["false_positive_rate"] is None else f"{k['false_positive_rate']:.0%}"
    theme.kpi_row([("Incidents", k["total_incidents"], "in period"),
                   ("Verified", k["verified_incidents"], "", "green"),
                   ("False-positive rate", fp, f"{k['false_positives']} of {k['decided']} reviewed", "amber"),
                   ("Avg verification", an.fmt_duration(k["avg_verification_s"]), "detection → verified")], per_row=4)

    if "demo" in src and an.demo_counts()["demo_incidents"]:
        theme.sim_banner("Synthetic demo incidents are included. Untick 'Include demo data' in the sidebar to exclude them.")

    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("### Category distribution")
        dist = an.incident_distribution(start, end, src)
        if dist.empty:
            theme.empty_state("No incidents in this period.")
        else:
            theme.plot(px.bar(dist, x="incidents", y="category", orientation="h"), 280, key="rp_dist")
    with b, st.container(border=True):
        st.markdown("### Incidents per day")
        days = 1 if kind == "daily" else 7
        d = an.incidents_by_day(max(days, 7), src, ref)
        theme.plot(px.bar(d, x="day", y="incidents"), 280, key="rp_day")

    with st.container(border=True):
        st.markdown("### Camera activity")
        cams = an.camera_activity(start, end, src)
        theme.table(cams)
    with st.container(border=True):
        st.markdown("### False-positive analysis")
        fpa = an.false_positive_analysis(start, end, src)
        if fpa.empty:
            theme.empty_state("No reviewed outcomes in this period.")
        else:
            theme.table(fpa)

    with st.container(border=True):
        st.markdown("### Export")
        from src import incident_manager as im
        inc = im.list_incidents()
        inc = inc[(inc["detected_at"] >= start) & (inc["detected_at"] < end) & inc["source"].isin(src)]
        e1, e2, e3 = st.columns(3)
        e1.download_button("⬇ Incidents CSV", inc.to_csv(index=False).encode(), f"incidents_{kind}_{ref}.csv",
                           "text/csv", width="stretch", disabled=inc.empty)
        e2.download_button("⬇ Camera activity CSV", cams.to_csv(index=False).encode(),
                           f"camera_activity_{kind}_{ref}.csv", "text/csv", width="stretch")
        if e3.button("Generate PDF report", type="primary", width="stretch"):
            with st.spinner("Building PDF…"):
                st.session_state["pdf_path"] = str(an.build_pdf_report(kind, ref, src))
        pdf = st.session_state.get("pdf_path")
        if pdf:
            from pathlib import Path
            p = Path(pdf)
            if p.exists():
                st.success(f"Saved to reports/{p.name}")
                st.download_button("⬇ Download PDF", p.read_bytes(), p.name, "application/pdf")
