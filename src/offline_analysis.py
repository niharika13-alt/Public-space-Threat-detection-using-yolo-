"""
Offline analysis of uploaded images and videos.

Re-uses the same building blocks as live monitoring (detector, tracker, safety-event
classifier, multi-frame verifier) so results are comparable with live behaviour.

Important differences, stated honestly in the UI:
  * IMAGE  = a single frame. Temporal verification is impossible, so nothing here is a
             verified incident. Results are "candidates" / "hints" that a human may send
             to the review queue.
  * VIDEO  = processed with VIDEO timestamps (not wall-clock) so rules such as
             "unattended for 15 s" behave exactly as they would live. Events that pass
             multi-frame verification can be saved as incidents; high-false-positive
             categories still go to the review queue.
"""
from __future__ import annotations

import logging
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

import config
from src import database as db
from src import evidence_manager as ev
from src import incident_manager as im
from src import response_router as router
from src.detection_engine import Detection, FramePacket, SafetyEventClassifier
from src.event_verification import EventVerifier
from src.tracking_engine import Tracker

log = logging.getLogger("sentinel.offline")

UPLOAD_CAMERA_ID = "UPLOAD"
CYAN, GRAY, AMBER, RED = (238, 211, 34), (150, 140, 128), (11, 158, 245), (86, 63, 244)   # BGR
IMAGE_EXT = ("jpg", "jpeg", "png", "bmp", "webp")
VIDEO_EXT = ("mp4", "avi", "mov", "mkv", "webm")


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass
class Finding:
    category: str
    kind: str                      # verified | review | candidate | hint
    confidence: float
    box: tuple[float, float, float, float]
    note: str
    time_s: float = 0.0
    hits: int = 0
    frame: Optional[np.ndarray] = None      # BGR snapshot for evidence


@dataclass
class ImageResult:
    name: str
    annotated_rgb: np.ndarray
    original_bgr: np.ndarray
    detections: list[Detection]
    findings: list[Finding]
    elapsed_ms: float


@dataclass
class VideoResult:
    name: str
    duration_s: float
    analysed_s: float
    sample_fps: float
    frames_analysed: int
    elapsed_s: float
    label_counts: dict[str, int]
    timeline: list[tuple[float, int, int]]            # (t, persons, total objects)
    findings: list[Finding]
    preview_frames: list[tuple[float, np.ndarray]]    # (t, RGB)
    suppressed: int = 0
    out_path: Optional[str] = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(name).name)[:60] or "upload"


def _resize(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > config.PROCESS_WIDTH:
        scale = config.PROCESS_WIDTH / w
        return cv2.resize(frame, (config.PROCESS_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return frame


def draw(frame: np.ndarray, dets: list[Detection], findings: list[Finding], hud: str = "") -> np.ndarray:
    """Annotated BGR copy: detections (cyan = safety-relevant class) + highlighted findings."""
    from src.detection_engine import relevant_labels
    rel = relevant_labels()
    img = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        col = CYAN if d.label in rel else GRAY
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
        tid = f"#{d.track_id} " if d.track_id else ""
        cv2.putText(img, f"{tid}{d.label} {d.confidence:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    for f in findings:
        x1, y1, x2, y2 = (int(v) for v in f.box)
        col = RED if f.kind in ("verified", "review") else AMBER
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), col, 2)
        cv2.putText(img, f.category, (x1, min(img.shape[0] - 6, y2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if hud:
        cv2.rectangle(img, (0, 0), (img.shape[1], 20), (24, 18, 12), -1)
        cv2.putText(img, hud, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CYAN, 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- #
# Image analysis (single frame)
# --------------------------------------------------------------------------- #
def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read this file as an image (supported: JPG, PNG, BMP, WEBP).")
    return img


def analyze_image(data: bytes, name: str, detector: Any, confidence: float,
                  settings: Optional[dict[str, Any]] = None) -> ImageResult:
    s = settings or db.all_settings()
    img = _resize(decode_image(data))
    t0 = time.perf_counter()
    dets = detector.detect(FramePacket(img, time.time(), 1, UPLOAD_CAMERA_ID), confidence)
    tracker, clf = Tracker(), SafetyEventClassifier(UPLOAD_CAMERA_ID)
    tracks = tracker.update(dets, 0.0)
    elapsed = (time.perf_counter() - t0) * 1000

    findings: list[Finding] = []
    # Rules that are meaningful on one frame
    for c in clf.evaluate(tracks, dets, 0.0, s):
        findings.append(Finding(c.category, "candidate", c.confidence, c.box,
                                f"{c.note}. Single image: NOT temporally verified.", frame=img))
    # Single-frame HINTS for rules that normally need time (clearly weaker evidence)
    persons = [d for d in dets if d.label == "person"]
    for p in persons:
        w, h = p.box[2] - p.box[0], max(p.box[3] - p.box[1], 1.0)
        if w / h >= float(s["fall_aspect_ratio"]):
            findings.append(Finding("Possible Fall / Person Down", "hint", p.confidence, p.box,
                                    f"person box is horizontal (w/h={w / h:.2f}); a still image cannot show "
                                    "how long - hint only", frame=img))
    for b in (d for d in dets if d.label in config.SAFETY_EVENTS["Unattended Baggage"]["source_classes"]):
        bx, by = (b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2
        nearest = min((math.hypot(bx - (p.box[0] + p.box[2]) / 2, by - (p.box[1] + p.box[3]) / 2)
                       for p in persons), default=float("inf"))
        if nearest > float(s["baggage_person_distance_px"]):
            findings.append(Finding("Unattended Baggage", "hint", b.confidence, b.box,
                                    f"'{b.label}' has no person within {int(s['baggage_person_distance_px'])} px; "
                                    "duration unknown from one image - hint only", frame=img))
    annotated = draw(img, dets, findings, f"{name[:30]}  {len(dets)} objects  {elapsed:.0f} ms")
    return ImageResult(name, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), img, dets, findings, elapsed)


# --------------------------------------------------------------------------- #
# Video analysis (full pipeline on video time)
# --------------------------------------------------------------------------- #
def analyze_video(path: str, name: str, detector: Any, confidence: float, *,
                  sample_fps: float = 5.0, max_seconds: float = 60.0,
                  settings: Optional[dict[str, Any]] = None, out_path: Optional[str] = None,
                  progress: Optional[Callable[[float, str], None]] = None,
                  should_stop: Optional[Callable[[], bool]] = None) -> VideoResult:
    s = settings or db.all_settings()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open this video file (supported: MP4, AVI, MOV, MKV, WEBM).")
    native = cap.get(cv2.CAP_PROP_FPS)
    native = native if native and 1 < native < 240 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / native if total > 0 else 0.0
    limit_s = min(max_seconds, duration) if duration else max_seconds
    step = max(1, round(native / max(sample_fps, 0.5)))
    eff_fps = native / step

    tracker, clf, ver = Tracker(max_missed=max(3, int(eff_fps * 2))), SafetyEventClassifier(UPLOAD_CAMERA_ID), \
        EventVerifier(UPLOAD_CAMERA_ID)
    findings: list[Finding] = []
    counts: Counter = Counter()
    timeline: list[tuple[float, int, int]] = []
    previews: list[tuple[float, np.ndarray]] = []
    suppressed = 0
    writer = None
    n_frames, idx, last_t = 0, 0, 0.0
    t_start = time.perf_counter()
    next_preview = 0.0

    try:
        while True:
            t = idx / native
            if t > limit_s or (should_stop and should_stop()):
                break
            if idx % step:                              # skipped frame: cheap grab only
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            frame = _resize(frame)
            dets = detector.detect(FramePacket(frame, t, idx, UPLOAD_CAMERA_ID), confidence)
            tracks = tracker.update(dets, t)
            cands = clf.evaluate(tracks, dets, t, s)
            fired: list[Finding] = []
            for o in ver.update(cands, t, s):
                if o.kind in ("verified", "review"):
                    f = Finding(o.candidate.category, o.kind, o.avg_conf, o.candidate.box,
                                f"{o.candidate.note}. {o.reason}", t, o.hits, frame.copy())
                    findings.append(f)
                    fired.append(f)
                else:
                    suppressed += 1
            counts.update(d.label for d in dets)
            timeline.append((round(t, 2), sum(1 for d in dets if d.label == "person"), len(dets)))
            n_frames += 1
            last_t = t

            if out_path or t >= next_preview:
                ann = draw(frame, dets, fired or [Finding(c.category, "candidate", c.confidence, c.box, "")
                                                  for c in cands],
                           f"{name[:24]}  t={t:6.1f}s  objs:{len(dets)}")
                if t >= next_preview and len(previews) < 8:
                    previews.append((round(t, 1), cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)))
                    next_preview = t + max(limit_s / 8, 1.0)
                if out_path:
                    if writer is None:
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), eff_fps,
                                                 (ann.shape[1], ann.shape[0]))
                    if writer.isOpened():
                        writer.write(ann)
            if progress and n_frames % 3 == 0:
                progress(min(1.0, t / max(limit_s, 1e-6)), f"t = {t:.0f}s / {limit_s:.0f}s · "
                                                          f"{len(findings)} finding(s)")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if progress:
        progress(1.0, "done")
    return VideoResult(name, duration, last_t, eff_fps, n_frames, time.perf_counter() - t_start,
                       dict(counts), timeline, findings, previews, suppressed,
                       out_path if (out_path and Path(out_path).exists()) else None)


# --------------------------------------------------------------------------- #
# Persisting findings (always a deliberate user action)
# --------------------------------------------------------------------------- #
def save_findings(findings: list[Finding], source_name: str, operator: str,
                  *, only_kinds: Optional[set[str]] = None) -> dict[str, int]:
    """
    verified  -> incident (Auto-Verified, status New) + pending dispatch proposal (still needs human approval)
    review / candidate / hint -> false-positive review queue (human decides)
    """
    made = {"incidents": 0, "reviews": 0}
    label = safe_name(source_name)
    for f in findings:
        if only_kinds and f.kind not in only_kinds:
            continue
        when = f" at t={f.time_s:.1f}s" if f.time_s else ""
        note = f"[UPLOAD] '{label}'{when}: {f.note}"
        frame = f.frame if f.frame is not None else np.zeros((360, 640, 3), np.uint8)
        eid, path = ev.save_snapshot(frame, UPLOAD_CAMERA_ID, box=f.box, caption=f.category, source="live")
        if f.kind == "verified":
            iid = im.create_incident(f.category, UPLOAD_CAMERA_ID, f.confidence, evidence_path=path,
                                     notes=note, source="live", actor=operator)
            ev.attach_to_incident(eid, iid)
            router.propose_dispatch(iid, actor=operator)
            made["incidents"] += 1
        else:
            db.execute("INSERT INTO review_queue(ts,camera_id,category,avg_conf,hits,reason,evidence_path) "
                       "VALUES(?,?,?,?,?,?,?)",
                       (db.now_iso(), UPLOAD_CAMERA_ID, f.category, round(float(f.confidence), 3),
                        int(f.hits), f"{note} ({f.kind})", path))
            made["reviews"] += 1
    return made
