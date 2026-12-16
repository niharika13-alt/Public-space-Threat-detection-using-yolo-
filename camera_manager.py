"""
Camera management: capture threads, source types, status tracking and
automatic reconnection.

Source kinds
------------
webcam     : source = "0", "1", ... (OpenCV device index)
file       : source = path to a video file (looped) - use consented/synthetic footage
rtsp       : source = rtsp:// or http:// stream URL (real CCTV/IP cameras)
simulated  : source = scenario name: normal | mixed | baggage | crowd | fall
             (synthetic rendered scene - clearly labelled in the UI and on the frame)

Each camera has ONE capture thread that always keeps the most recent frame, so
slow AI inference never causes a growing frame backlog (important on 8 GB CPUs).
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

import config
from src import database as db
from src.detection_engine import FramePacket

log = logging.getLogger("sentinel.camera")

SIM_SCENARIOS = ["mixed", "normal", "baggage", "crowd", "fall"]
SIM_W, SIM_H = 640, 360


# --------------------------------------------------------------------------- #
# Synthetic scene renderer (for demos/tests; ground truth goes to the simulated detector)
# --------------------------------------------------------------------------- #

def _walkers(t: float, n: int, seed_offset: int = 0) -> list[dict]:
    """n people walking left<->right in the upper band of the scene."""
    objs = []
    for i in range(n):
        k = i + seed_offset
        speed = 22 + (k * 7) % 26                       # px/s
        direction = 1 if k % 2 == 0 else -1
        span = SIM_W + 80
        x = (k * 97 + direction * speed * t) % span - 40
        y_base = 70 + (k * 23) % 60                      # top of box
        w, h = 34, 92
        objs.append({"label": "person", "conf": 0.78 + (k % 5) * 0.03,
                     "box": (x, y_base, x + w, y_base + h)})
    return objs


def sim_objects(scenario: str, t: float) -> list[dict]:
    """Ground-truth objects at scenario time t (seconds)."""
    if scenario == "mixed":
        period = 90.0
        tt = t % period
        objs = _walkers(t, 3)
        if 5 <= tt < 85:
            objs.append({"label": "backpack", "conf": 0.82, "box": (470, 290, 502, 322)})
        if 35 <= tt < 60:
            objs += _walkers(t, 8, seed_offset=3)
        if 65 <= tt < 85:
            objs.append({"label": "person", "conf": 0.80, "box": (190, 235, 300, 275)})
        return objs
    period = 60.0
    tt = t % period
    objs = _walkers(t, 3)
    active = 3 <= tt < 55
    if scenario == "baggage" and active:
        objs.append({"label": "suitcase", "conf": 0.84, "box": (470, 280, 515, 325)})
    elif scenario == "crowd" and active:
        objs += _walkers(t, 9, seed_offset=3)
    elif scenario == "fall" and active:
        objs.append({"label": "person", "conf": 0.80, "box": (190, 235, 300, 275)})
    return objs


def render_sim_frame(scenario: str, t: float) -> tuple[np.ndarray, list[dict]]:
    img = np.zeros((SIM_H, SIM_W, 3), np.uint8)
    img[:] = (38, 30, 22)
    for y in range(0, SIM_H, 6):                           # floor gradient
        shade = 22 + int(26 * y / SIM_H)
        img[y:y + 6, :] = (shade + 10, shade + 4, shade - 4)
    for x in range(0, SIM_W, 64):                          # perspective-ish grid
        cv2.line(img, (x, 180), (int(SIM_W / 2 + (x - SIM_W / 2) * 1.8), SIM_H), (60, 52, 40), 1)
    for y in (180, 215, 260, 320):
        cv2.line(img, (0, y), (SIM_W, y), (60, 52, 40), 1)
    objs = sim_objects(scenario, t)
    for o in objs:
        x1, y1, x2, y2 = (int(v) for v in o["box"])
        if o["label"] == "person":
            w, h = x2 - x1, y2 - y1
            if w > h:   # lying person
                cv2.rectangle(img, (x1, y1 + 8), (x2, y2), (150, 120, 70), -1)
                cv2.circle(img, (x1 + 8, y1 + 14), 10, (180, 190, 210), -1)
            else:
                cv2.rectangle(img, (x1 + 4, y1 + 24), (x2 - 4, y2), (150, 120, 70), -1)
                cv2.circle(img, ((x1 + x2) // 2, y1 + 12), 11, (180, 190, 210), -1)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (60, 130, 200), -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (40, 90, 150), 2)
    cv2.putText(img, f"SIMULATED CAMERA - SYNTHETIC SCENE [{scenario}]", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 211, 34), 1, cv2.LINE_AA)
    return img, objs


# --------------------------------------------------------------------------- #
# Capture thread
# --------------------------------------------------------------------------- #

class CameraStream:
    STATUSES = ("stopped", "connecting", "online", "reconnecting", "error")

    def __init__(self, cam_id: str, name: str, kind: str, source: str):
        self.cam_id, self.name, self.kind, self.source = cam_id, name, kind, source
        self.status = "stopped"
        self.last_error = ""
        self.capture_fps = 0.0
        self.frame_no = 0
        self.reconnects = 0
        self.last_frame_time = 0.0
        self._latest: Optional[FramePacket] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sim_t0 = time.time()

    # -- public ------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.status = "connecting"
        self._thread = threading.Thread(target=self._run, name=f"cap-{self.cam_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.status = "stopped"
        with self._lock:
            self._latest = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def latest(self) -> Optional[FramePacket]:
        with self._lock:
            return self._latest

    # -- internals ---------------------------------------------------------
    def _open(self) -> Optional[cv2.VideoCapture]:
        try:
            if self.kind == "webcam":
                idx = int(self.source)
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(self.source)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            if cap is not None:
                cap.release()
            self.last_error = f"Could not open {self.kind} source '{self.source}'"
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        return None

    def _publish(self, frame: np.ndarray, meta: Optional[dict] = None) -> None:
        h, w = frame.shape[:2]
        if w != config.PROCESS_WIDTH:
            scale = config.PROCESS_WIDTH / w
            frame = cv2.resize(frame, (config.PROCESS_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        self.frame_no += 1
        pkt = FramePacket(frame, time.time(), self.frame_no, self.cam_id, meta or {})
        with self._lock:
            self._latest = pkt
        self.last_frame_time = pkt.ts

    def _run(self) -> None:
        try:
            if self.kind == "simulated":
                self._run_sim()
            else:
                self._run_capture()
        except Exception as exc:    # never let a thread die silently
            log.exception("Capture thread crashed for %s", self.cam_id)
            self.status, self.last_error = "error", f"{type(exc).__name__}: {exc}"

    def _run_sim(self) -> None:
        scenario = self.source if self.source in SIM_SCENARIOS else "mixed"
        self._sim_t0 = time.time()
        self.status = "online"
        fps, interval, tick, n = 15.0, 1 / 15.0, time.time(), 0
        while not self._stop.is_set():
            t = time.time() - self._sim_t0
            frame, objs = render_sim_frame(scenario, t)
            self._publish(frame, {"sim_objects": objs, "simulated": True, "sim_t": t})
            n += 1
            if n % 15 == 0:
                now = time.time()
                self.capture_fps = 15 / max(now - tick, 1e-6)
                tick = now
            self._stop.wait(interval)

    def _run_capture(self) -> None:
        backoff, fails = 1.0, 0
        cap = None
        while not self._stop.is_set():
            if cap is None:
                self.status = "connecting" if self.reconnects == 0 else "reconnecting"
                cap = self._open()
                if cap is None:
                    self.status = "reconnecting" if self.reconnects else "error"
                    self.reconnects += 1
                    log.warning("%s: %s (retry in %.0fs)", self.cam_id, self.last_error, backoff)
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
                backoff, fails = 1.0, 0
                self.status, self.last_error = "online", ""
                native = cap.get(cv2.CAP_PROP_FPS) or 0
                frame_delay = (1.0 / native) if (self.kind == "file" and 1 < native < 120) else 0.0
                tick, n = time.time(), 0

            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                if self.kind == "file":                      # loop the video file
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    fails += 1
                    if fails > 5:                            # file unreadable
                        cap.release()
                        cap, fails = None, 0
                        self.last_error = "Video file could not be read"
                        self.reconnects += 1
                    continue
                fails += 1
                if fails >= 20:                              # camera dropped -> recover
                    log.warning("%s: lost connection, reconnecting", self.cam_id)
                    cap.release()
                    cap, fails = None, 0
                    self.status, self.last_error = "reconnecting", "Stream interrupted"
                    self.reconnects += 1
                else:
                    self._stop.wait(0.05)
                continue
            fails = 0
            self._publish(frame)
            n += 1
            if n % 15 == 0:
                now = time.time()
                self.capture_fps = 15 / max(now - tick, 1e-6)
                tick = now
            if frame_delay:
                self._stop.wait(max(0.0, frame_delay - (time.time() - t0)))
        if cap is not None:
            cap.release()


# --------------------------------------------------------------------------- #
# Registry (DB-backed)
# --------------------------------------------------------------------------- #

class CameraManager:
    def __init__(self) -> None:
        self.streams: dict[str, CameraStream] = {}
        self._lock = threading.RLock()

    # -- DB records ---------------------------------------------------------
    @staticmethod
    def records():
        return db.query("SELECT * FROM cameras ORDER BY id")

    @staticmethod
    def record(cam_id: str):
        return db.query_one("SELECT * FROM cameras WHERE id=?", (cam_id,))

    @staticmethod
    def seed_defaults() -> None:
        if db.query_one("SELECT 1 FROM cameras LIMIT 1"):
            return
        now = db.now_iso()
        db.executemany(
            "INSERT INTO cameras(id,name,kind,source,location,enabled,created_at) VALUES(?,?,?,?,?,?,?)",
            [("CAM-01", "Simulated Concourse", "simulated", "mixed", "Main concourse (SYNTHETIC)", 1, now),
             ("CAM-02", "Local Webcam", "webcam", "0", "Development laptop", 0, now)])

    def add_camera(self, name: str, kind: str, source: str, location: str = "") -> str:
        if kind not in ("webcam", "file", "simulated", "rtsp"):
            raise ValueError(f"Unsupported camera kind {kind!r}")
        if not name.strip():
            raise ValueError("Camera name is required")
        if kind == "webcam" and not str(source).strip().isdigit():
            raise ValueError("Webcam source must be a device index such as 0 or 1")
        if kind == "file" and not os.path.isfile(source):
            raise ValueError(f"Video file not found: {source}")
        if kind == "rtsp" and not str(source).lower().startswith(("rtsp://", "http://", "https://")):
            raise ValueError("Stream URL must start with rtsp://, http:// or https://")
        if kind == "simulated" and source not in SIM_SCENARIOS:
            raise ValueError(f"Scenario must be one of {SIM_SCENARIOS}")
        rows = db.query("SELECT id FROM cameras")
        nums = [int(r["id"].split("-")[1]) for r in rows if r["id"].startswith("CAM-") and r["id"][4:].isdigit()]
        cam_id = f"CAM-{(max(nums) + 1 if nums else 1):02d}"
        db.execute("INSERT INTO cameras(id,name,kind,source,location,enabled,created_at) VALUES(?,?,?,?,?,?,?)",
                   (cam_id, name.strip(), kind, str(source), location.strip(), 1, db.now_iso()))
        return cam_id

    def remove_camera(self, cam_id: str) -> None:
        self.stop(cam_id)
        db.execute("DELETE FROM cameras WHERE id=?", (cam_id,))

    def update_camera(self, cam_id: str, name: str, location: str) -> None:
        db.execute("UPDATE cameras SET name=?, location=? WHERE id=?", (name.strip(), location.strip(), cam_id))

    def set_enabled(self, cam_id: str, enabled: bool) -> None:
        db.execute("UPDATE cameras SET enabled=? WHERE id=?", (int(enabled), cam_id))
        if not enabled:
            self.stop(cam_id)

    # -- runtime ------------------------------------------------------------
    def start(self, cam_id: str) -> CameraStream:
        with self._lock:
            rec = self.record(cam_id)
            if rec is None:
                raise KeyError(cam_id)
            running = [s for s in self.streams.values() if s.running and s.cam_id != cam_id]
            if len(running) >= config.MAX_CAMERAS:
                raise RuntimeError(f"Maximum of {config.MAX_CAMERAS} concurrent cameras reached "
                                   "(8 GB RAM guidance). Stop one first.")
            s = self.streams.get(cam_id)
            if s is None or (s.kind, s.source) != (rec["kind"], rec["source"]):
                if s:
                    s.stop()
                s = CameraStream(cam_id, rec["name"], rec["kind"], rec["source"])
                self.streams[cam_id] = s
            s.name = rec["name"]
            s.start()
            return s

    def stop(self, cam_id: str) -> None:
        with self._lock:
            s = self.streams.get(cam_id)
            if s:
                s.stop()

    def stop_all(self) -> None:
        for cid in list(self.streams):
            self.stop(cid)

    def stream(self, cam_id: str) -> Optional[CameraStream]:
        return self.streams.get(cam_id)

    def status(self, cam_id: str) -> str:
        s = self.streams.get(cam_id)
        return s.status if s else "stopped"

    def running_ids(self) -> list[str]:
        return [cid for cid, s in self.streams.items() if s.running]

    @staticmethod
    def probe(kind: str, source: str) -> tuple[bool, str]:
        """Quick connectivity test used by the 'Test source' button."""
        if kind == "simulated":
            return True, "Simulated source needs no hardware."
        try:
            cap = (cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if (kind == "webcam" and os.name == "nt")
                   else cv2.VideoCapture(int(source) if kind == "webcam" else source))
            if not cap.isOpened():
                return False, "Could not open the source."
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                return False, "Opened, but no frame could be read."
            h, w = frame.shape[:2]
            return True, f"OK - received a {w}x{h} frame."
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
