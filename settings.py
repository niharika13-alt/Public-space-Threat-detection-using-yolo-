"""Page 9 - System Settings."""
from __future__ import annotations

import platform
import sys

import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import database as db
from src import evidence_manager as ev


def render(svc: Services) -> None:
    theme.page_header("System Settings", "Detection, verification and system configuration (saved to SQLite)")
    pl = svc.pipeline
    s = db.all_settings()

    tab_d, tab_v, tab_s = st.tabs(["Detection", "Verification & events", "System & data"])

    with tab_d, st.form("detect_form"):
        local = sorted(p.name for p in config.MODELS_DIR.glob("*.pt"))
        options = [config.ENSEMBLE_NAME] + sorted(set(["yolov8n.pt", "yolo11n.pt"] + local))
        cur = s["active_model"]
        model = st.selectbox("YOLO model", options if cur in options else options + [cur],
                             index=(options if cur in options else options + [cur]).index(cur),
                             help="'ensemble' = gun model + COCO (person/knife/scissors) + fire/smoke detection together (recommended). Nano models recommended for CPU. Custom models: copy a .pt file into models/. "
                                  "Official weights download automatically on first use (internet needed once).")
        c1, c2, c3 = st.columns(3)
        conf = c1.slider("Confidence threshold", 0.10, 0.90, float(s["confidence"]), 0.05)
        imgsz = c2.select_slider("Inference size (px)", [256, 320, 416, 480, 640], value=int(s["imgsz"]),
                                 help="Smaller = faster on CPU")
        fps = c3.slider("Analysis FPS per camera", 1, 15, int(s["process_fps"]))
        if st.form_submit_button("Save detection settings", type="primary"):
            for k, v in dict(active_model=model, confidence=conf,
                             imgsz=imgsz, process_fps=fps).items():
                db.set_setting(k, v)
            pl.invalidate_settings()
            st.success("Saved. Running cameras pick this up within a couple of seconds "
                       "(a new YOLO model loads on first frame).")
    with tab_d:
        ds = pl.detector_status()
        st.caption(f"Real cameras → YOLO model **{ds['model']}** (CPU). Simulated cameras → labelled simulated detector. "
                   f"YOLO loaded: **{ds['ready']}**" + (f", error: {ds['error']}" if ds["error"] else ""))

    with tab_v, st.form("verify_form"):
        st.markdown("##### Event rules")
        c1, c2, c3 = st.columns(3)
        crowd = c1.number_input("Crowd limit (persons)", 2, 100, int(s["crowd_limit"]))
        bag_s = c2.number_input("Unattended baggage (s)", 3.0, 600.0, float(s["baggage_seconds"]))
        bag_d = c3.number_input("Bag-person distance (px)", 20, 600, int(s["baggage_person_distance_px"]))
        c1, c2 = st.columns(2)
        fall_r = c1.number_input("Fall aspect ratio (w/h)", 0.8, 3.0, float(s["fall_aspect_ratio"]), 0.05)
        fall_s = c2.number_input("Fall duration (s)", 1.0, 60.0, float(s["fall_seconds"]))
        st.markdown("##### Multi-frame verification")
        c1, c2, c3, c4 = st.columns(4)
        win = c1.number_input("Window (frames)", 3, 60, int(s["verify_window_frames"]))
        hits = c2.number_input("Min hits in window", 1, 60, int(s["verify_min_hits"]))
        avg = c3.number_input("Min avg confidence", 0.1, 0.99, float(s["verify_min_avg_conf"]), 0.01)
        floor = c4.number_input("Review floor", 0.05, 0.9, float(s["review_conf_floor"]), 0.01)
        cool = st.number_input("Duplicate suppression cooldown (s)", 0, 3600, int(s["dedup_cooldown_s"]))
        if st.form_submit_button("Save verification settings", type="primary"):
            if hits > win:
                st.error("Min hits cannot exceed the window size.")
            elif floor > avg:
                st.error("Review floor cannot be higher than the minimum average confidence.")
            else:
                for k, v in dict(crowd_limit=crowd, baggage_seconds=bag_s, baggage_person_distance_px=bag_d,
                                 fall_aspect_ratio=fall_r, fall_seconds=fall_s, verify_window_frames=win,
                                 verify_min_hits=hits, verify_min_avg_conf=avg, review_conf_floor=floor,
                                 dedup_cooldown_s=cool).items():
                    db.set_setting(k, v)
                pl.invalidate_settings()
                st.success("Saved")
    with tab_v:
        if st.button("Reset all settings to defaults"):
            db.execute("DELETE FROM settings WHERE key!='routing'")
            pl.invalidate_settings()
            st.rerun()

    with tab_s:
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("### Demo data")
            st.caption("Synthetic incidents, evidence and review items - always labelled DEMO.")
            if st.button("Load synthetic demo data", width="stretch"):
                from src.demo_data import seed_demo_incidents
                st.success(f"Created {seed_demo_incidents()} synthetic incidents")
            if st.button("Remove all demo data", width="stretch"):
                st.success(f"Removed {db.wipe_demo_data()} demo incidents")
            ret = st.number_input("Evidence retention (days)", 1, 3650, int(s["evidence_retention_days"]))
            if st.button("Save retention"):
                db.set_setting("evidence_retention_days", int(ret))
                st.success("Saved")
        with b, st.container(border=True):
            st.markdown("### System information")
            try:
                import torch, ultralytics
                ml = f"torch {torch.__version__}, ultralytics {ultralytics.__version__}"
            except Exception as exc:
                ml = f"not importable ({type(exc).__name__}) - simulated backend still works"
            st.markdown(f"- **App:** {config.APP_NAME} v{config.APP_VERSION}\n"
                        f"- **Python:** {sys.version.split()[0]} on {platform.system()}\n"
                        f"- **ML stack:** {ml}\n- **Database:** `{config.DB_PATH}`\n"
                        f"- **Max concurrent cameras:** {config.MAX_CAMERAS}\n- **Dispatch mode:** SIMULATED (human approval required)")
            if st.button("Open log tail"):
                p = config.LOGS_DIR / "sentinel.log"
                st.code("\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]) if p.exists()
                        else "(log is empty)")
