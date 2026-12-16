"""
Detection engine.

Two clearly separated layers (as required by the project brief):

1. GENERAL OBJECT DETECTION  -> `YoloDetector` (or `SimulatedDetector` for demos)
   Returns generic labelled boxes such as "person", "backpack", "knife".
   A COCO-trained YOLO model can ONLY output its 80 trained classes. It cannot
   recognise fire, smoke, fights, or medical emergencies by itself.

2. SAFETY-EVENT CLASSIFICATION -> `SafetyEventClassifier`
   Turns generic detections + tracks into *candidate* safety events using
   explicit, documented heuristics (crowd count, unattended bag dwell time,
   horizontal-person persistence, ...). Categories that need a specialised
   model (Fire / Smoke) only activate when a model emitting those class names is
   loaded. Candidates are NEVER incidents: they must pass the multi-frame
   verification engine first (src/event_verification.py).
"""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

import config

if TYPE_CHECKING:  # pragma: no cover
    from src.tracking_engine import Track

log = logging.getLogger("sentinel.detect")

# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #


@dataclass
class FramePacket:
    """A frame plus metadata handed from camera -> detector."""
    frame: np.ndarray
    ts: float
    frame_no: int
    camera_id: str = ""
    meta: dict = field(default_factory=dict)   # simulated sources put ground-truth objects here


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in processed-frame pixels
    track_id: Optional[int] = None


@dataclass
class CandidateEvent:
    """A safety-event hypothesis for the CURRENT frame (not yet verified)."""
    category: str
    key: str                       # stable identity inside a camera, e.g. "bag-7"
    confidence: float
    box: tuple[float, float, float, float]
    camera_id: str
    ts: float
    note: str = ""
    requires_review: bool = False  # heuristics with high false-positive risk


class DetectorUnavailable(RuntimeError):
    """Raised when a detector backend cannot be initialised."""


# --------------------------------------------------------------------------- #
# Backend 1: real YOLO (Ultralytics) on CPU
# --------------------------------------------------------------------------- #

class YoloDetector:
    """Thin CPU-optimised wrapper around an Ultralytics YOLO model."""

    def __init__(self, model_name: str = "yolov8n.pt",
                 imgsz: int = config.INFERENCE_IMGSZ,
                 aliases: Optional[dict[str, str]] = None,
                 keep: Optional[list[str]] = None,
                 conf_floor: Optional[float] = None):
        self.model_name = model_name
        self.imgsz = imgsz
        self.aliases = {str(k): v for k, v in (aliases or {}).items()}
        self.keep = set(keep) if keep else None
        self.conf_floor = conf_floor
        self._model: Any = None
        self._lock = threading.Lock()
        self.class_names: dict[int, str] = {}
        self.load_error: Optional[str] = None

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from ultralytics import YOLO
        except Exception as exc:  # ImportError or torch DLL problems on Windows
            self.load_error = f"Ultralytics/PyTorch import failed: {exc}"
            raise DetectorUnavailable(self.load_error) from exc

        try:
            torch.set_num_threads(config.TORCH_THREADS)
            local = config.MODELS_DIR / self.model_name
            path = str(local) if local.exists() or Path(self.model_name).name == self.model_name \
                else self.model_name
            # If the file is missing, Ultralytics downloads official weights
            # (yolov8n.pt etc.) to this path on first run (needs internet once).
            model = YOLO(path)
            self.class_names = {}
            for k, v in dict(model.names).items():
                name = self.aliases.get(str(v), v)          # alias only applies to numeric/unnamed classes
                if isinstance(name, str) and name.lower() in ("fire", "smoke", "gun"):
                    name = name.lower()                     # "Fire" / "SMOKE" -> fire / smoke
                self.class_names[int(k)] = name
            # Warm-up so the first real frame is not slow.
            model.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8), imgsz=self.imgsz,
                          device="cpu", verbose=False)
            self._model = model
            self.load_error = None
            log.info("YOLO model loaded: %s (%d classes)", self.model_name, len(self.class_names))
        except Exception as exc:
            self.load_error = f"Could not load model '{self.model_name}': {exc}"
            raise DetectorUnavailable(self.load_error) from exc

    @property
    def ready(self) -> bool:
        return self._model is not None

    # -- inference ----------------------------------------------------------
    def detect(self, packet: FramePacket, confidence: float = config.DEFAULT_CONFIDENCE) -> list[Detection]:
        if self._model is None:
            self.load()
        if self.conf_floor is not None:
            confidence = min(confidence, self.conf_floor)
        with self._lock:  # one inference at a time keeps RAM and CPU bounded
            results = self._model.predict(packet.frame, imgsz=self.imgsz, conf=confidence,
                                          device="cpu", verbose=False)
        out: list[Detection] = []
        if not results:
            return out
        r = results[0]
        if r.boxes is None:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            label = self.class_names.get(int(k), str(k))
            if self.keep is not None and label not in self.keep:
                continue
            out.append(Detection(label, float(c), (float(x1), float(y1), float(x2), float(y2))))
        return out


# --------------------------------------------------------------------------- #
# Fire / smoke heuristic (colour + temporal motion). NOT a trained model.
# --------------------------------------------------------------------------- #

class _CamState:
    __slots__ = ("gray", "ts", "frame_no", "fire_hist", "smoke_hist")

    def __init__(self) -> None:
        self.gray: Optional[np.ndarray] = None
        self.ts = -1e9
        self.frame_no = -1
        self.fire_hist: list[float] = []
        self.smoke_hist: list[float] = []


class FireSmokeHeuristic:
    """
    Very light OpenCV heuristic so fire/smoke can be flagged without a trained model.

    FIRE  : bright, saturated orange/yellow blob (HSV) that FLICKERS between frames.
            A still image can only give a weak, low-confidence hint (no flicker evidence).
    SMOKE : low-saturation grey/white, low-texture blob that is MOVING while the camera
            itself is steady. Needs >= 2 consecutive frames (never reported for a still image).

    Limits (be honest): orange clothing/lights, sunsets, fog, steam, clouds, dust and shaky
    cameras can fool it. Every result is `requires_review`; use a trained fire/smoke model
    (models/fire_smoke.pt) for real deployments.
    """
    model_name = "fire-smoke-heuristic"
    ready = True
    load_error = None
    class_names: dict[int, str] = {0: "fire", 1: "smoke"}
    W = 160                                   # analysis width

    def __init__(self) -> None:
        self._cams: dict[str, _CamState] = {}

    def load(self) -> None:
        return

    def detect(self, packet: FramePacket, confidence: float = config.DEFAULT_CONFIDENCE) -> list[Detection]:
        import cv2
        frame = packet.frame
        h0, w0 = frame.shape[:2]
        scale = self.W / float(w0)
        small = cv2.resize(frame, (self.W, max(8, int(h0 * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        st = self._cams.setdefault(packet.camera_id or "-", _CamState())
        dt = packet.ts - st.ts
        has_prev = (st.gray is not None and st.gray.shape == gray.shape
                    and packet.frame_no > st.frame_no and 0 < dt <= 2.0)
        diff = np.abs(gray - st.gray) if has_prev else None
        if not has_prev:
            st.fire_hist.clear()
            st.smoke_hist.clear()
        st.gray, st.ts, st.frame_no = gray, packet.ts, packet.frame_no

        inv = 1.0 / scale
        scale_box = lambda b: (b[0] * inv, b[1] * inv, (b[0] + b[2]) * inv, (b[1] + b[3]) * inv)  # noqa: E731
        out: list[Detection] = []
        area_total = float(gray.shape[0] * gray.shape[1])
        k = np.ones((3, 3), np.uint8)

        # ---------------- FIRE ----------------
        hch, sch, vch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        fire_mask = ((hch >= 3) & (hch <= 32) & (sch >= 110) & (vch >= 200)).astype(np.uint8)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, k)
        fire_mask = cv2.dilate(fire_mask, k, iterations=2)
        n, _, stats, _ = cv2.connectedComponentsWithStats(fire_mask, 8)
        best_fire = 0.0
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a / area_total < 0.004 or a / area_total > 0.6:
                continue
            region = (slice(y, y + h), slice(x, x + w))
            core = float(((vch[region] >= 235) & (sch[region] >= 90)).mean())   # bright yellow-orange core
            if core < 0.12:                             # real flames have a bright yellow-white core
                continue
            if diff is None:
                if a / area_total < 0.02:
                    continue
                score = 0.42
            else:
                if float(diff.mean()) > 15.0:           # camera itself moving: flicker is meaningless
                    continue
                flicker = float(diff[region].mean())
                if flicker < 6.0:                       # static orange object, not flames
                    continue
                score = min(0.65, 0.35 + 0.02 * flicker + 0.2 * core)
            best_fire = max(best_fire, score)
            if score >= min(confidence, 0.40):
                out.append(Detection("fire", float(score), scale_box((x, y, w, h))))

        # ---------------- SMOKE ----------------
        if diff is not None:
            cam_motion = float(diff.mean())
            if cam_motion < 10.0:                       # steady camera only
                smoke = ((sch <= 45) & (vch >= 90) & (vch <= 230)).astype(np.uint8)
                lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
                lap = cv2.blur(lap, (5, 5))
                smoke &= (lap < 6.0).astype(np.uint8)    # smooth / low texture
                smoke &= (diff >= 3.0).astype(np.uint8)  # but changing
                smoke = cv2.morphologyEx(smoke, cv2.MORPH_OPEN, k)
                smoke = cv2.morphologyEx(smoke, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                n, _, stats, _ = cv2.connectedComponentsWithStats(smoke, 8)
                for i in range(1, n):
                    x, y, w, h, a = stats[i]
                    if a / area_total < 0.03:
                        continue
                    fill = a / float(max(w * h, 1))
                    score = min(0.55, 0.30 + 0.5 * (a / area_total) + 0.1 * fill)
                    if score >= min(confidence, 0.40):
                        out.append(Detection("smoke", float(score), scale_box((x, y, w, h))))
        return out


def _iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dedupe(dets: list[Detection], thr: float = 0.5) -> list[Detection]:
    """Two models may report the same object (e.g. knife from COCO AND sharp_objects.pt): keep the best."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        if not any(k.label == d.label and _iou(k.box, d.box) >= thr for k in kept):
            kept.append(d)
    return kept


class CompositeDetector:
    """
    Runs several detectors on every frame and merges their detections.
    Default ensemble = custom GUN model + COCO (person / knife / scissors / bags)
    + optional fire_smoke.pt + built-in fire/smoke heuristic.
    """

    model_name = config.ENSEMBLE_NAME

    def __init__(self, imgsz: int = config.INFERENCE_IMGSZ):
        self.imgsz = imgsz
        self.members: list[Any] = []
        self.skipped: list[str] = []
        self.load_error: Optional[str] = None
        self.class_names: dict[int, str] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        members: list[Any] = []
        skipped: list[str] = []
        problems: list[str] = []
        for prof in config.MODEL_PROFILES:
            path = config.MODELS_DIR / prof["file"]
            if not path.exists():
                if prof.get("optional"):
                    skipped.append(f"{prof['file']} (optional, not found)")
                else:
                    problems.append(f"{prof['file']} not found in models/")
                continue
            det = YoloDetector(prof["file"], self.imgsz, prof.get("aliases"), prof.get("keep"), prof.get("conf"))
            try:
                det.load()
                members.append(det)
            except DetectorUnavailable as exc:
                (skipped if prof.get("optional") else problems).append(f"{prof['file']}: {exc}")
        if config.FIRE_SMOKE_HEURISTIC:
            members.append(FireSmokeHeuristic())
        if not any(isinstance(m, YoloDetector) for m in members):
            self.load_error = "No YOLO model could be loaded. " + "; ".join(problems)
            raise DetectorUnavailable(self.load_error)
        self.members, self.skipped = members, skipped
        self.load_error = ("; ".join(problems)) or None
        names: set[str] = set()
        for m in members:
            names.update(m.class_names.values())
        self.class_names = dict(enumerate(sorted(names)))
        self._loaded = True
        log.info("Ensemble ready: %s", ", ".join(getattr(m, "model_name", "?") for m in members))

    @property
    def ready(self) -> bool:
        return self._loaded

    def detect(self, packet: FramePacket, confidence: float = config.DEFAULT_CONFIDENCE) -> list[Detection]:
        if not self._loaded:
            self.load()
        out: list[Detection] = []
        for m in self.members:
            try:
                out.extend(m.detect(packet, confidence))
            except Exception:                                        # one bad member must not kill the rest
                log.exception("member %s failed", getattr(m, "model_name", "?"))
        return _dedupe(out)


# --------------------------------------------------------------------------- #
# Backend 2: simulated detector (for demos/tests; clearly labelled in the UI)
# --------------------------------------------------------------------------- #

class SimulatedDetector:
    """
    Reads ground-truth objects attached by SimulatedSource and adds realistic
    confidence jitter / occasional misses. This is NOT computer vision - it is
    a labelled stand-in so the full pipeline can be demonstrated without a
    model, GPU, or real footage.
    """
    model_name = "simulated"
    ready = True
    load_error = None
    class_names: dict[int, str] = {}

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)

    def load(self) -> None:
        return

    def detect(self, packet: FramePacket, confidence: float = config.DEFAULT_CONFIDENCE) -> list[Detection]:
        out: list[Detection] = []
        for obj in packet.meta.get("sim_objects", []):
            if self._rng.random() < 0.04:           # occasional missed detection
                continue
            conf = min(0.99, max(0.05, obj["conf"] + self._rng.uniform(-0.07, 0.07)))
            if conf < confidence:
                continue
            x1, y1, x2, y2 = obj["box"]
            j = lambda: self._rng.uniform(-2, 2)    # noqa: E731 - small localisation jitter
            out.append(Detection(obj["label"], conf, (x1 + j(), y1 + j(), x2 + j(), y2 + j())))
        return out


# --------------------------------------------------------------------------- #
# Safety-event classification (heuristics on generic detections)
# --------------------------------------------------------------------------- #

def _union(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


class SafetyEventClassifier:
    """
    Per-camera classifier. Call `evaluate()` once per analysed frame.
    Output = candidate events currently satisfying a heuristic rule.
    """

    def __init__(self, camera_id: str):
        self.camera_id = camera_id

    def evaluate(self, tracks: list["Track"], detections: list[Detection],
                 ts: float, s: dict[str, Any]) -> list[CandidateEvent]:
        cands: list[CandidateEvent] = []
        persons = [t for t in tracks if t.label == "person"]
        events_cfg = config.SAFETY_EVENTS

        # 1) Crowd congestion -------------------------------------------------
        if len(persons) >= int(s["crowd_limit"]):
            conf = float(np.mean([p.confidence for p in persons]))
            cands.append(CandidateEvent(
                "Crowd Congestion", "crowd", conf, _union([p.box for p in persons]),
                self.camera_id, ts, f"{len(persons)} persons (limit {int(s['crowd_limit'])})"))

        # 2) Unattended baggage ----------------------------------------------
        bag_labels = events_cfg["Unattended Baggage"]["source_classes"]
        for bag in (t for t in tracks if t.label in bag_labels):
            if bag.age < 1.0:
                continue
            bx, by = bag.center
            nearest = min((math.hypot(bx - p.center[0], by - p.center[1]) for p in persons),
                          default=float("inf"))
            hist = bag.history
            moved = (math.hypot(hist[-1][1][0] - hist[0][1][0], hist[-1][1][1] - hist[0][1][1])
                     if len(hist) > 1 else 0.0)
            unattended = nearest > float(s["baggage_person_distance_px"]) and moved < 40
            if unattended:
                bag.unattended_since = bag.unattended_since or ts
                if ts - bag.unattended_since >= float(s["baggage_seconds"]):
                    cands.append(CandidateEvent(
                        "Unattended Baggage", f"bag-{bag.track_id}", bag.confidence, bag.box,
                        self.camera_id, ts,
                        f"{bag.label} unattended {ts - bag.unattended_since:.0f}s"))
            else:
                bag.unattended_since = None

        # 3) Possible fall / person down -------------------------------------
        for p in persons:
            ratio = p.width / max(p.height, 1.0)
            if ratio >= float(s["fall_aspect_ratio"]) and p.age >= 1.0:
                p.horizontal_since = p.horizontal_since or ts
                if ts - p.horizontal_since >= float(s["fall_seconds"]):
                    cands.append(CandidateEvent(
                        "Possible Fall / Person Down", f"fall-{p.track_id}", p.confidence, p.box,
                        self.camera_id, ts,
                        f"person box horizontal (w/h={ratio:.2f}) for {ts - p.horizontal_since:.0f}s",
                        requires_review=True))
            else:
                p.horizontal_since = None

        # 4) Sharp object (COCO knife / scissors) ------------------------------
        sharp = events_cfg["Sharp Object Detected"]["source_classes"]
        for t in (t for t in tracks if t.label in sharp):
            cands.append(CandidateEvent(
                "Sharp Object Detected", f"sharp-{t.track_id}", t.confidence, t.box,
                self.camera_id, ts, f"'{t.label}' class detected", requires_review=True))

        # 4b) Weapon (gun) - custom model class 'gun' ------------------------
        gun_labels = events_cfg["Weapon (Gun) Detected"]["custom_classes"]
        for d in detections:
            if d.label.lower() in gun_labels:
                cands.append(CandidateEvent(
                    "Weapon (Gun) Detected", "gun", d.confidence, d.box, self.camera_id, ts,
                    "custom weapon model: 'gun'", requires_review=True))

        # 5) Fire / smoke (trained model class OR built-in heuristic) ---------
        custom = events_cfg["Fire / Smoke"]["custom_classes"]
        for d in detections:
            if d.label.lower() in custom:
                cands.append(CandidateEvent(
                    "Fire / Smoke", f"fire-{d.label.lower()}", d.confidence, d.box,
                    self.camera_id, ts, f"custom-model class '{d.label}'", requires_review=True))
        return cands


def relevant_labels() -> set[str]:
    """Labels worth logging to the DB (others are drawn but not stored)."""
    labels: set[str] = set()
    for cfg in config.SAFETY_EVENTS.values():
        labels.update(cfg.get("source_classes", []))
        labels.update(cfg.get("custom_classes", []))
    return labels


def build_detector(backend: str, model_name: str, imgsz: int):
    if backend == "simulated":
        return SimulatedDetector()
    if model_name == config.ENSEMBLE_NAME:
        return CompositeDetector(imgsz)
    return YoloDetector(model_name, imgsz)
