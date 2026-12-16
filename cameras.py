"""Page 3 - Camera Management."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src.camera_manager import SIM_SCENARIOS


def render(svc: Services) -> None:
    theme.page_header("Camera Management", "Register webcams, CCTV video files, IP/RTSP streams and simulated sources")
    cams, pl = svc.cameras, svc.pipeline
    records = cams.records()

    with st.container(border=True):
        st.markdown("### Registered cameras")
        if not records:
            theme.empty_state("No cameras registered.")
        for r in records:
            stream = cams.stream(r["id"])
            status = stream.status if stream else "stopped"
            c = st.columns([1.1, 2.2, 1.2, 2.4, 1.3, 1.0, 1.0, 1.0, 1.0])
            c[0].markdown(f"**{r['id']}**")
            c[1].markdown(r["name"] + ("  \n<span style='color:#F59E0B;font-size:.72rem'>SIMULATED</span>"
                                       if r["kind"] == "simulated" else ""), unsafe_allow_html=True)
            c[2].markdown(r["kind"])
            c[3].markdown(f"`{r['source']}`")
            c[4].markdown(theme.cam_status(status), unsafe_allow_html=True)
            running = bool(stream and stream.running)
            if c[5].button("Stop" if running else "Start", key=f"ss_{r['id']}", width="stretch"):
                try:
                    pl.stop_camera(r["id"]) if running else pl.start_camera(r["id"])
                except Exception as exc:
                    st.error(str(exc))
                st.rerun()
            if c[6].button("Test", key=f"t_{r['id']}", width="stretch", help="Open the source and read one frame"):
                ok, msg = cams.probe(r["kind"], r["source"])
                (st.success if ok else st.error)(f"{r['id']}: {msg}")
            en = c[7].toggle("On", value=bool(r["enabled"]), key=f"en_{r['id']}", help="Auto-start with 'Start all'")
            if en != bool(r["enabled"]):
                cams.set_enabled(r["id"], en)
                st.rerun()
            if c[8].button("Delete", key=f"del_{r['id']}", width="stretch"):
                st.session_state["confirm_delete"] = r["id"]
        cid = st.session_state.get("confirm_delete")
        if cid:
            st.warning(f"Delete camera {cid}? Its incidents and evidence are kept.")
            a, b, _ = st.columns([1, 1, 6])
            if a.button("Confirm delete", type="primary"):
                pl.stop_camera(cid)
                cams.remove_camera(cid)
                st.session_state.pop("confirm_delete")
                st.rerun()
            if b.button("Cancel"):
                st.session_state.pop("confirm_delete")
                st.rerun()

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("### Add camera")
        kind = st.selectbox("Source type", ["file", "webcam", "rtsp", "simulated"],
                            format_func={"file": "CCTV video file", "webcam": "Webcam", "rtsp": "IP / RTSP stream",
                                         "simulated": "Simulated scene (synthetic)"}.get)
        name = st.text_input("Camera name", placeholder="e.g. Platform 2 North")
        location = st.text_input("Location (optional)")
        if kind == "simulated":
            source = st.selectbox("Scenario", SIM_SCENARIOS, help="mixed cycles baggage → crowd → person-down")
        elif kind == "webcam":
            source = st.text_input("Device index", "0")
        elif kind == "rtsp":
            source = st.text_input("Stream URL", placeholder="rtsp://user:pass@192.168.1.10:554/stream")
        else:
            source = st.text_input("Video file path", placeholder=r"C:\videos\consented_test.mp4")
            up = st.file_uploader("…or upload a video", type=["mp4", "avi", "mov", "mkv"])
            if up is not None:
                dest = config.DATA_DIR / "uploads"
                dest.mkdir(exist_ok=True)
                safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in up.name)
                (dest / safe).write_bytes(up.getbuffer())
                source = str(dest / safe)
                st.caption(f"Saved to {source}")
        st.caption("Use synthetic or consented footage only.")
        if st.button("Add camera", type="primary"):
            try:
                new_id = cams.add_camera(name, kind, source, location)
                st.success(f"Added {new_id}")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    with right, st.container(border=True):
        st.markdown("### Rename / relocate")
        if records:
            pick = st.selectbox("Camera", [r["id"] for r in records], key="edit_cam")
            rec = cams.record(pick)
            n = st.text_input("Name", rec["name"], key=f"nm_{pick}")
            loc = st.text_input("Location", rec["location"] or "", key=f"lc_{pick}")
            if st.button("Save changes"):
                if not n.strip():
                    st.error("Name cannot be empty")
                else:
                    cams.update_camera(pick, n, loc)
                    st.success("Saved")
                    st.rerun()
        st.markdown("### Health")
        rows = []
        for r in records:
            s = cams.stream(r["id"])
            rows.append({"camera": r["id"], "status": s.status if s else "stopped",
                         "capture_fps": round(s.capture_fps, 1) if s else 0,
                         "frames": s.frame_no if s else 0, "reconnects": s.reconnects if s else 0,
                         "last_error": (s.last_error if s else "") or "-"})
        if rows:
            theme.table(pd.DataFrame(rows))
        st.caption("Dropped streams reconnect automatically with exponential back-off (1 s → 30 s).")
