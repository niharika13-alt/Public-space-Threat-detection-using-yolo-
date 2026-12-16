"""Page - Upload Analysis (images and videos)."""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import database as db
from src import offline_analysis as oa
from src.detection_engine import DetectorUnavailable

UPLOAD_DIR = config.DATA_DIR / "uploads"


def render(svc: Services) -> None:
    theme.page_header("Upload Analysis", "Analyse an image or a video file with the same YOLO pipeline as live monitoring")
    theme.info_banner("Real YOLO inference on your file (CPU). Use only synthetic or consented footage. "
                      "Nothing is saved to the incident database unless you press a 'Save' button.")
    tab_img, tab_vid = st.tabs(["🖼 Image analysis", "🎞 Video analysis"])
    with tab_img:
        _image_tab(svc)
    with tab_vid:
        _video_tab(svc)


def _detector(svc: Services):
    try:
        det = svc.pipeline.get_detector()
        if not det.ready:
            with st.spinner("Loading YOLO model (first time only)…"):
                det.load()
        return det
    except DetectorUnavailable as exc:
        st.error(f"YOLO is unavailable: {exc}")
        return None


def _findings_table(findings: list[oa.Finding], with_time: bool) -> None:
    rows = [{"type": f.kind, "category": f.category, **({"time (s)": f.time_s} if with_time else {}),
             "confidence": round(f.confidence, 2), "details": f.note} for f in findings]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- #
def _image_tab(svc: Services) -> None:
    s = db.all_settings()
    up = st.file_uploader("Upload an image", type=list(oa.IMAGE_EXT), key="up_image")
    conf = st.slider("Detection confidence", 0.10, 0.90, float(s["confidence"]), 0.05, key="img_conf")
    if up is None:
        theme.empty_state("Upload a JPG / PNG / BMP / WEBP image to begin.")
        return
    if st.button("Analyse image", type="primary", key="go_img"):
        det = _detector(svc)
        if det is not None:
            try:
                st.session_state["img_result"] = oa.analyze_image(up.getvalue(), up.name, det, conf, s)
            except ValueError as exc:
                st.error(str(exc))
    res: oa.ImageResult | None = st.session_state.get("img_result")
    if res is None or res.name != up.name:
        st.image(up.getvalue(), caption="Preview (not analysed yet)", width="stretch")
        return

    left, right = st.columns([3, 2])
    with left:
        st.image(res.annotated_rgb, caption=f"{res.name} · {len(res.detections)} objects · {res.elapsed_ms:.0f} ms",
                 width="stretch")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(res.annotated_rgb, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button("⬇ Download annotated image", buf.tobytes(), f"annotated_{oa.safe_name(res.name)}.jpg",
                               "image/jpeg")
    with right:
        st.markdown("### Detected objects")
        if res.detections:
            df = pd.DataFrame([{"object": d.label, "confidence": round(d.confidence, 2)} for d in res.detections])
            summary = df.groupby("object").agg(count=("object", "size"), avg_conf=("confidence", "mean")).reset_index()
            summary["avg_conf"] = summary["avg_conf"].round(2)
            st.dataframe(summary, width="stretch", hide_index=True)
        else:
            theme.empty_state("No objects above the confidence threshold.")

    with st.container(border=True):
        st.markdown("### Safety-event findings")
        st.caption("A single image cannot be temporally verified. 'candidate' = rule satisfied in this frame; "
                   "'hint' = weaker clue for rules that normally need time. A person must review them.")
        if res.findings:
            _findings_table(res.findings, with_time=False)
            if st.button(f"Send {len(res.findings)} finding(s) to the review queue", key="save_img"):
                made = oa.save_findings(res.findings, res.name, theme.operator())
                st.success(f"Added {made['reviews']} item(s) to the review queue (Incident Management → review queue).")
        else:
            st.success("No safety-event rule matched in this image.")


# --------------------------------------------------------------------------- #
def _video_tab(svc: Services) -> None:
    s = db.all_settings()
    up = st.file_uploader("Upload a video", type=list(oa.VIDEO_EXT), key="up_video")
    c1, c2, c3, c4 = st.columns(4)
    conf = c1.slider("Confidence", 0.10, 0.90, float(s["confidence"]), 0.05, key="vid_conf")
    fps = c2.slider("Analysis FPS", 1, 10, int(s["process_fps"]), key="vid_fps",
                    help="Frames analysed per second of video. Lower = faster on CPU.")
    max_s = c3.slider("Analyse first … seconds", 10, 300, 60, 10, key="vid_max")
    export = c4.toggle("Create annotated video", value=True, key="vid_export")
    if up is None:
        theme.empty_state("Upload an MP4 / AVI / MOV / MKV / WEBM video to begin.")
        return

    if st.button("Analyse video", type="primary", key="go_vid"):
        det = _detector(svc)
        if det is not None:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            for old in UPLOAD_DIR.glob("annotated_*.mp4"):         # keep the folder small
                old.unlink(missing_ok=True)
            tag = uuid.uuid4().hex[:8]
            src = UPLOAD_DIR / f"tmp_{tag}{Path(up.name).suffix.lower()}"
            src.write_bytes(up.getbuffer())
            out = str(UPLOAD_DIR / f"annotated_{tag}.mp4") if export else None
            bar = st.progress(0.0, text="Starting…")
            try:
                st.session_state["vid_result"] = oa.analyze_video(
                    str(src), up.name, det, conf, sample_fps=fps, max_seconds=max_s, settings=s, out_path=out,
                    progress=lambda p, msg: bar.progress(p, text=msg))
            except ValueError as exc:
                st.error(str(exc))
            finally:
                src.unlink(missing_ok=True)
                bar.empty()

    res: oa.VideoResult | None = st.session_state.get("vid_result")
    if res is None or res.name != up.name:
        return

    verified = [f for f in res.findings if f.kind == "verified"]
    review = [f for f in res.findings if f.kind == "review"]
    theme.kpi_row([
        ("Analysed", f"{res.analysed_s:.0f}s", f"of {res.duration_s:.0f}s video" if res.duration_s else "", "cyan"),
        ("Frames", res.frames_analysed, f"{res.sample_fps:.1f} FPS sampling", "cyan"),
        ("Verified events", len(verified), "passed multi-frame check", "red" if verified else "muted"),
        ("For human review", len(review), "high-false-positive categories", "amber" if review else "muted"),
        ("Processing time", f"{res.elapsed_s:.0f}s", f"{res.frames_analysed / max(res.elapsed_s, 1e-6):.1f} frames/s", "green"),
    ], per_row=5)

    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("### Objects over time")
        if res.timeline:
            df = pd.DataFrame(res.timeline, columns=["time (s)", "persons", "all objects"])
            theme.plot(px.line(df, x="time (s)", y=["persons", "all objects"], labels={"variable": "", "value": "count"}), 260, key="vid_tl")
    with b, st.container(border=True):
        st.markdown("### Detections by class")
        if res.label_counts:
            lc = pd.DataFrame(sorted(res.label_counts.items(), key=lambda kv: -kv[1])[:12], columns=["object", "detections"])
            theme.plot(px.bar(lc, x="object", y="detections"), 260, key="vid_lc")
        else:
            theme.empty_state("No objects detected.")

    with st.container(border=True):
        st.markdown("### Safety-event findings")
        st.caption("'verified' = persisted across enough frames (multi-frame verification). 'review' = needs a human "
                   f"decision. {res.suppressed} duplicate/low-confidence event(s) were suppressed.")
        if res.findings:
            _findings_table(res.findings, with_time=True)
            cols = st.columns(min(4, len(res.findings)))
            for i, f in enumerate(res.findings[:8]):
                with cols[i % len(cols)]:
                    st.image(cv2.cvtColor(oa.draw(f.frame, [], [f]), cv2.COLOR_BGR2RGB),
                             caption=f"{f.category} · t={f.time_s:.1f}s", width="stretch")
            x, y, _ = st.columns([2, 2, 3])
            if x.button(f"Save findings ({len(verified)} incident(s), {len(review)} review)", type="primary", key="save_vid"):
                made = oa.save_findings(res.findings, res.name, theme.operator())
                st.success(f"Created {made['incidents']} incident(s) and {made['reviews']} review item(s). "
                           "Dispatch stays pending until a human approves it.")
        else:
            st.success("No safety event was verified in the analysed part of this video.")

    if res.out_path and Path(res.out_path).exists():
        with st.container(border=True):
            st.markdown("### Annotated video")
            st.caption("Saved as MP4 (mp4v codec). Some browsers cannot play it inline, so download it and open it "
                       "in VLC / Windows Media Player. Key frames are shown above and below.")
            st.download_button("⬇ Download annotated video", Path(res.out_path).read_bytes(),
                               f"annotated_{oa.safe_name(res.name)}.mp4", "video/mp4")
    if res.preview_frames:
        with st.expander("Preview frames", expanded=not res.findings):
            cols = st.columns(4)
            for i, (t, rgb) in enumerate(res.preview_frames):
                cols[i % 4].image(rgb, caption=f"t = {t}s", width="stretch")
