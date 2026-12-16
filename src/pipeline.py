"""
Background processing pipeline.

For every running camera one processing thread executes, at a CPU-friendly rate:

    latest frame -> detector (YOLO / simulated) -> tracker -> safety classifier
                 -> multi-frame verifier -> incident / review queue / evidence

The Streamlit UI only *reads* the shared `CameraRuntime` objects; all heavy work
stays in background threads so the dashboard remains responsive.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import cv2
import numpy as np

import config
from src import database as db
from src import evidence_manager as ev
from src import incident_manager as im
from src import response_router as router
from src.camera_manager import CameraManager
from src.detection_engine import (DetectorUnavailable, SafetyEventClassifier, build_detector,
                                  relevant_labels, FramePacket, Detection)
from src.event_verification import EventVerifier, VerificationOutcome
from src.tracking_engine import Tracker

log = logging.getLogger("sentinel.pipeline")

CYAN, GRAY, AMBER, RED = (238, 211, 34), (150, 140, 128), (11, 158, 245), (86, 63, 244)   # BGR


@dataclass
class CameraRuntime:
    cam_id: str
    tracker: Tracker = field(default_factory=Tracker)
    verifier: Optional[EventVerifier] = None
    classifier: Optional[SafetyEventClassifier] = None
    annotated_rgb: Optional[np.ndarray] = None
    proc_fps: float = 0.0
    latency_ms: float = 0.0
    frames_processed: int = 0
    counts: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    recent_events: deque = field(default_factory=lambda: deque(maxlen=30))
    error: str = ""
    thread: Optional[threading.Thread] = None
    stop: threading.Event = field(default_factory=threading.Event)
    flash_until: float = 0.0
    flash_text: str = ""


class PipelineService:
    def __init__(self, cameras: CameraManager):
        self.cameras = cameras
        self.runtime: dict[str, CameraRuntime] = {}
        self._detector = None
        self._detector_key: Optional[tuple] = None
        self._det_lock = threading.Lock()
        self._settings_cache: dict[str, Any] = {}
        self._settings_ts = 0.0
        self._relevant = relevant_labels()
        self.prune()

    # ------------------------------------------------------------------ #
    # Settings / detector
    # ------------------------------------------------------------------ #
    def settings(self) -> dict[str, Any]:
        if time.time() - self._settings_ts > 1.5:
            self._settings_cache = db.all_settings()
            self._settings_ts = time.time()
        return self._settings_cache

    def invalidate_settings(self) -> None:
        self._settings_ts = 0.0

    def _get_detector(self, s: dict[str, Any]):
        key = ("yolo", s["active_model"], int(s["imgsz"]))
        with self._det_lock:
            if self._detector is None or key != self._detector_key:
                self._detector = build_detector(*key)
                self._detector_key = key
            return self._detector

    def get_detector(self):
        """Shared YOLO detector (also used by Upload Analysis)."""
        return self._get_detector(self.settings())

    def detector_status(self) -> dict[str, Any]:
        s = self.settings()
        d = self._detector
        return {"backend": "yolo", "model": s["active_model"],
                "ready": bool(d and d.ready), "error": getattr(d, "load_error", None) if d else None}

    @staticmethod
    def prune() -> None:
        try:
            db.execute("DELETE FROM detections WHERE ts < datetime('now','-14 day','localtime')")
            db.execute("DELETE FROM metrics WHERE ts < datetime('now','-7 day','localtime')")
        except Exception:                                    # pragma: no cover
            log.exception("prune failed")

    # ------------------------------------------------------------------ #
    # Start / stop
    # ------------------------------------------------------------------ #
    def start_camera(self, cam_id: str) -> None:
        self.cameras.start(cam_id)
        rt = self.runtime.get(cam_id)
        if rt and rt.thread and rt.thread.is_alive():
            return
        rt = CameraRuntime(cam_id)
        rt.verifier, rt.classifier = EventVerifier(cam_id), SafetyEventClassifier(cam_id)
        self.runtime[cam_id] = rt
        rt.thread = threading.Thread(target=self._loop, args=(rt,), name=f"proc-{cam_id}", daemon=True)
        rt.thread.start()

    def stop_camera(self, cam_id: str) -> None:
        rt = self.runtime.get(cam_id)
        if rt:
            rt.stop.set()
            if rt.thread:
                rt.thread.join(timeout=4)
        self.cameras.stop(cam_id)
        if rt:
            rt.annotated_rgb, rt.proc_fps = None, 0.0

    def stop_all(self) -> None:
        for cid in list(self.runtime):
            self.stop_camera(cid)

    def start_enabled(self) -> None:
        for r in self.cameras.records():
            if r["enabled"]:
                try:
                    self.start_camera(r["id"])
                except Exception as exc:
                    log.warning("Could not start %s: %s", r["id"], exc)

    def running_ids(self) -> list[str]:
        return [c for c, rt in self.runtime.items() if rt.thread and rt.thread.is_alive()]

    def system_fps(self) -> float:
        return round(sum(rt.proc_fps for rt in self.runtime.values()), 1)

    # ------------------------------------------------------------------ #
    # Processing loop
    # ------------------------------------------------------------------ #
    def _loop(self, rt: CameraRuntime) -> None:
        last_no, last_metric, det_buf = -1, time.time(), []
        fps_ema, next_det_retry, last_done = 0.0, 0.0, None
        sim_detector = build_detector("simulated", "", 0)
        while not rt.stop.is_set():
            try:
                stream = self.cameras.stream(rt.cam_id)
                s = self.settings()
                pkt = stream.latest() if stream else None
                if pkt is None or pkt.frame_no == last_no:
                    rt.stop.wait(0.02)
                    continue
                last_no = pkt.frame_no
                t0 = time.perf_counter()

                # Synthetic cameras use the clearly-labelled simulated detector; real sources use YOLO.
                detector = sim_detector if pkt.meta.get("simulated") else self._get_detector(s)
                if not detector.ready:
                    if time.time() < next_det_retry:
                        rt.annotated_rgb = self._banner(pkt.frame, rt.error or "Detector not ready")
                        rt.stop.wait(0.2)
                        continue
                    try:
                        detector.load()
                        rt.error = ""
                    except DetectorUnavailable as exc:
                        rt.error = str(exc)[:300]
                        next_det_retry = time.time() + 10
                        continue

                dets = detector.detect(pkt, float(s["confidence"]))
                tracks = rt.tracker.update(dets, pkt.ts)
                cands = rt.classifier.evaluate(tracks, dets, pkt.ts, s)
                outcomes = rt.verifier.update(cands, pkt.ts, s)
                for o in outcomes:
                    self._handle_outcome(rt, o, pkt)
                rt.candidates = rt.verifier.snapshot(s)
                rt.counts = dict(Counter(d.label for d in dets))
                rt.annotated_rgb = self._annotate(pkt, dets, cands, rt, s)

                rt.frames_processed += 1
                rt.latency_ms = (time.perf_counter() - t0) * 1000
                now_t = time.perf_counter()
                if last_done is not None:                      # achieved analysis rate (EMA)
                    inst = 1.0 / max(now_t - last_done, 1e-3)
                    fps_ema = inst if fps_ema == 0 else 0.8 * fps_ema + 0.2 * inst
                last_done = now_t
                rt.proc_fps = round(fps_ema, 1)

                # detection history (sampled to keep the DB small)
                if rt.frames_processed % 3 == 0:
                    ts_iso = datetime.fromtimestamp(pkt.ts).isoformat(timespec="seconds")
                    for d in dets:
                        if d.label in self._relevant:
                            x1, y1, x2, y2 = d.box
                            det_buf.append((ts_iso, rt.cam_id, pkt.frame_no, d.label, round(d.confidence, 3),
                                            x1, y1, x2, y2, d.track_id))
                    if len(det_buf) >= 20:
                        db.executemany("INSERT INTO detections(ts,camera_id,frame_no,label,confidence,"
                                       "x1,y1,x2,y2,track_id) VALUES(?,?,?,?,?,?,?,?,?,?)", det_buf)
                        det_buf = []
                if time.time() - last_metric > 10:
                    db.execute("INSERT INTO metrics(ts,camera_id,fps,latency_ms) VALUES(?,?,?,?)",
                               (db.now_iso(), rt.cam_id, rt.proc_fps, round(rt.latency_ms, 1)))
                    last_metric = time.time()

                # pace to the configured analysis rate
                budget = 1.0 / max(float(s["process_fps"]), 0.5)
                rt.stop.wait(max(0.0, budget - (time.perf_counter() - t0)))
            except Exception as exc:                          # keep the loop alive
                log.exception("Pipeline error on %s", rt.cam_id)
                rt.error = f"{type(exc).__name__}: {exc}"[:300]
                rt.stop.wait(1.0)
        if det_buf:
            try:
                db.executemany("INSERT INTO detections(ts,camera_id,frame_no,label,confidence,"
                               "x1,y1,x2,y2,track_id) VALUES(?,?,?,?,?,?,?,?,?,?)", det_buf)
            except Exception:                                 # pragma: no cover
                pass

    # ------------------------------------------------------------------ #
    # Outcomes -> incidents / review queue
    # ------------------------------------------------------------------ #
    def _handle_outcome(self, rt: CameraRuntime, o: VerificationOutcome, pkt: FramePacket) -> None:
        c = o.candidate
        detected_iso = datetime.fromtimestamp(o.first_seen).isoformat(timespec="seconds")
        db.execute("INSERT INTO events(ts,camera_id,category,outcome,avg_conf,hits) VALUES(?,?,?,?,?,?)",
                   (db.now_iso(), rt.cam_id, c.category, o.kind, round(o.avg_conf, 3), o.hits))
        rt.recent_events.appendleft((datetime.now().strftime("%H:%M:%S"), c.category, o.kind))

        if o.kind == "verified":
            eid, path = ev.save_snapshot(pkt.frame, rt.cam_id, box=c.box, caption=c.category,
                                         source="demo" if pkt.meta.get("simulated") else "live")
            iid = im.create_incident(c.category, rt.cam_id, o.avg_conf, detected_at=detected_iso,
                                     evidence_path=path, notes=f"{c.note}. {o.reason}",
                                     source="demo" if pkt.meta.get("simulated") else "live")
            ev.attach_to_incident(eid, iid)
            router.propose_dispatch(iid)
            db.execute("UPDATE events SET incident_id=? WHERE id=(SELECT MAX(id) FROM events WHERE camera_id=?)",
                       (iid, rt.cam_id))
            rt.flash_until, rt.flash_text = time.time() + 6, f"INCIDENT {iid}: {c.category}"
            log.info("Incident %s created (%s on %s)", iid, c.category, rt.cam_id)
        elif o.kind == "review":
            eid, path = ev.save_snapshot(pkt.frame, rt.cam_id, box=c.box, caption=f"REVIEW {c.category}",
                                         source="demo" if pkt.meta.get("simulated") else "live")
            db.execute("INSERT INTO review_queue(ts,camera_id,category,avg_conf,hits,reason,evidence_path) "
                       "VALUES(?,?,?,?,?,?,?)",
                       (db.now_iso(), rt.cam_id, c.category, round(o.avg_conf, 3), o.hits,
                        f"{'[DEMO] ' if pkt.meta.get('simulated') else ''}{c.note}. {o.reason}", path))
            rt.flash_until, rt.flash_text = time.time() + 6, f"REVIEW QUEUE: {c.category}"

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _banner(frame: np.ndarray, text: str) -> np.ndarray:
        img = frame.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (30, 30, 120), -1)
        cv2.putText(img, f"DETECTOR UNAVAILABLE: {text[:70]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _annotate(self, pkt: FramePacket, dets: list[Detection], cands, rt: CameraRuntime,
                  s: dict[str, Any]) -> np.ndarray:
        img = pkt.frame.copy()
        for d in dets:
            x1, y1, x2, y2 = (int(v) for v in d.box)
            col = CYAN if d.label in self._relevant else GRAY
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
            tid = f"#{d.track_id} " if d.track_id else ""
            cv2.putText(img, f"{tid}{d.label} {d.confidence:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        need = int(s["verify_min_hits"])
        states = {(c["category"], c["key"]): c for c in rt.candidates}
        for c in cands:
            x1, y1, x2, y2 = (int(v) for v in c.box)
            st = states.get((c.category, c.key))
            decided = st and st["state"] in ("verified", "review")
            col = RED if decided else AMBER
            cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), col, 2)
            label = c.category + (f"  {st['hits']}/{need}" if st and not decided else f"  [{st['state'].upper()}]" if st else "")
            cv2.putText(img, label, (x1, min(img.shape[0] - 6, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 22), (24, 18, 12), -1)
        hud = (f"{rt.cam_id}  {datetime.now().strftime('%H:%M:%S')}  "
               f"{rt.proc_fps:.1f} FPS  {rt.latency_ms:.0f} ms  objs:{len(dets)}")
        cv2.putText(img, hud, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, CYAN, 1, cv2.LINE_AA)
        if time.time() < rt.flash_until:
            cv2.rectangle(img, (0, h - 28), (w, h), (40, 30, 150), -1)
            cv2.putText(img, rt.flash_text[:80], (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
