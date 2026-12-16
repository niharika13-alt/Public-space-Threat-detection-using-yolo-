"""Page 4 - AI Detection Analytics."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import analytics_engine as an


def render(svc: Services) -> None:
    theme.page_header("AI Detection Analytics", "What the model sees, what the rules infer, and what survives verification")
    pl = svc.pipeline
    ds = pl.detector_status()
    if any(r["kind"] == "simulated" for r in svc.cameras.records()):
        theme.sim_banner("Simulated cameras are registered - their detections come from a SIMULATED detector "
                         "and are mixed into the statistics below.")

    tab1, tab2, tab3 = st.tabs(["Detections", "Verification funnel", "Safety-event catalogue"])

    with tab1:
        hours = st.select_slider("Window", [1, 6, 24, 72, 168], value=24, format_func=lambda h: f"last {h} h")
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("### Detections by class")
            df = an.detections_by_label(hours)
            if df.empty:
                theme.empty_state("No stored detections yet. Run a camera for a while.")
            else:
                fig = px.bar(df, x="label", y="detections", hover_data=["avg_confidence"])
                theme.plot(fig, 300, key="an_lbl")
        with c2, st.container(border=True):
            st.markdown("### Detections over time")
            df = an.detections_over_time(min(hours, 6))
            if df.empty:
                theme.empty_state("No data in the last hours.")
            else:
                fig = px.line(df, x="minute", y="detections", color="label")
                theme.plot(fig, 300, key="an_time")
        with st.container(border=True):
            st.markdown("### Processing performance")
            f = an.fps_history(max(1, min(hours, 6)))
            if f.empty:
                theme.empty_state("No performance samples yet (recorded every 10 s per running camera).")
            else:
                fig = px.line(f, x="ts", y="fps", color="camera_id", labels={"fps": "analysis FPS"})
                theme.plot(fig, 260, key="an_fps")
                st.caption(f"Mean latency {f['latency_ms'].mean():.0f} ms · mean FPS {f['fps'].mean():.1f}")

    with tab2:
        with st.container(border=True):
            st.markdown("### Verification outcomes")
            out = an.event_outcomes()
            if out.empty:
                theme.empty_state("No candidate events have been decided yet.")
            else:
                c1, c2 = st.columns([2, 1])
                with c1:
                    fig = px.bar(out, x="outcome", y="events", color="outcome")
                    fig.update_layout(showlegend=False)
                    theme.plot(fig, 300, key="an_out")
                with c2:
                    theme.table(out)
            st.caption("verified → incident · review → human review queue · suppressed_duplicate → cooldown · "
                       "discarded_low_conf → below confidence floor")
        with st.container(border=True):
            st.markdown("### False-positive analysis by category")
            fpa = an.false_positive_analysis(sources=theme.sources())
            if fpa.empty:
                theme.empty_state("No human-reviewed outcomes yet.")
            else:
                theme.table(fpa)

    with tab3:
        theme.info_banner("General object detection ≠ safety-event classification. A COCO-trained YOLO only outputs "
                          "80 generic classes. Safety events are inferred by explicit rules, or need a specialised model.")
        rows = []
        for name, c in config.SAFETY_EVENTS.items():
            active = c["method"] == "heuristic"
            rows.append({"Safety event": name, "Method": "Heuristic on generic detections" if active else
                         "Requires specialised model", "Severity": c["severity"],
                         "Input classes": ", ".join(c.get("source_classes", c.get("custom_classes", []))),
                         "Status": "Active" if active else "Inactive until a custom model is loaded",
                         "Description": c["description"]})
        theme.table(pd.DataFrame(rows))
        st.caption("Fire/Smoke becomes active when the selected model outputs classes named 'fire' or 'smoke' "
                   "(place the weights in models/ and pick them in System Settings).")
