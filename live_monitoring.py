"""Page 2 - Live Monitoring."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import theme
from dashboard.context import Services
from src import database as db


def render(svc: Services) -> None:
    theme.page_header("Live Monitoring", "Real-time video analysis · detection → tracking → multi-frame verification")
    pl, cams = svc.pipeline, svc.cameras
    s = db.all_settings()
    records = cams.records()
    if not records:
        theme.empty_state("No cameras registered. Add one in Camera Management.")
        return

    ds = pl.detector_status()
    theme.info_banner(f"Real cameras → YOLO '{ds['model']}' on CPU (generic COCO objects) + heuristic safety rules")
    if any(r["kind"] == "simulated" for r in records):
        theme.sim_banner("Cameras of kind 'simulated' render a SYNTHETIC scene analysed by a SIMULATED detector "
                         "(ground-truth boxes with noise) - this demonstrates the pipeline, it is not computer vision.")

    # --- controls -------------------------------------------------------------
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        names = {r["id"]: f'{r["id"]} · {r["name"]}' for r in records}
        chosen = c1.multiselect("Cameras to display", list(names), default=[r["id"] for r in records if r["enabled"]]
                                or [records[0]["id"]], format_func=names.get)
        conf = c2.slider("Detection confidence", 0.10, 0.90, float(s["confidence"]), 0.05,
                         help="Minimum detector confidence. Saved globally.")
        if abs(conf - float(s["confidence"])) > 1e-9:
            db.set_setting("confidence", conf)
            pl.invalidate_settings()
        auto = c3.toggle("Auto-refresh (1 s)", value=True)
        if c4.button("▶ Start selected", width="stretch", type="primary"):
            for cid in chosen:
                try:
                    pl.start_camera(cid)
                except Exception as exc:
                    st.error(f"{cid}: {exc}")
            st.rerun()
        if c4.button("■ Stop selected", width="stretch"):
            for cid in chosen:
                pl.stop_camera(cid)
            st.rerun()

    if not chosen:
        theme.empty_state("Select at least one camera.")
        return

    def feeds() -> None:
        cols = st.columns(2 if len(chosen) > 1 else 1)
        for i, cid in enumerate(chosen):
            rec = cams.record(cid)
            stream = cams.stream(cid)
            rt = pl.runtime.get(cid)
            status = stream.status if stream else "stopped"
            with cols[i % len(cols)], st.container(border=True):
                kind_tag = " · SIMULATED" if rec["kind"] == "simulated" else ""
                st.markdown(f'**{cid} · {rec["name"]}** &nbsp; {theme.cam_status(status)}'
                            f'<span style="color:#8A9BB5;font-size:.78rem">{kind_tag}</span>', unsafe_allow_html=True)
                if rt is not None and rt.annotated_rgb is not None and status in ("online", "reconnecting"):
                    st.image(rt.annotated_rgb, channels="RGB", width="stretch")
                else:
                    msg = "Camera stopped" if status == "stopped" else (stream.last_error if stream else "") or status
                    theme.empty_state(msg)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Analysis FPS", f"{rt.proc_fps:.1f}" if rt else "-")
                m2.metric("Latency", f"{rt.latency_ms:.0f} ms" if rt else "-")
                m3.metric("Capture FPS", f"{stream.capture_fps:.0f}" if stream else "-")
                m4.metric("Reconnects", stream.reconnects if stream else 0)
                if rt and rt.error:
                    st.warning(rt.error)
                if stream and stream.last_error and status != "online":
                    st.caption(f"⚠ {stream.last_error}")
                if rt and rt.counts:
                    st.caption("Objects: " + ", ".join(f"{k} × {v}" for k, v in sorted(rt.counts.items())))
        # verification state
        rows = [c for cid in chosen if (rt := pl.runtime.get(cid)) for c in rt.candidates]
        with st.container(border=True):
            st.markdown("### Event verification state")
            st.caption("A candidate becomes an incident only after enough consistent frames "
                       "(Settings → verification). Nothing is dispatched from a single detection.")
            if rows:
                df = pd.DataFrame(rows)
                df["progress"] = df["hits"] / df["needed"].clip(lower=1)
                st.dataframe(df[["camera_id", "category", "key", "hits", "needed", "window", "avg_conf", "state", "progress"]],
                             width="stretch", hide_index=True,
                             column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1)})
            else:
                st.caption("No active candidate events.")
            ev = [(cid, *e) for cid in chosen if (rt := pl.runtime.get(cid)) for e in list(rt.recent_events)[:5]]
            if ev:
                st.dataframe(pd.DataFrame(ev, columns=["camera", "time", "category", "outcome"]),
                             width="stretch", hide_index=True)

    (st.fragment(run_every=1.0)(feeds) if auto else feeds)()
