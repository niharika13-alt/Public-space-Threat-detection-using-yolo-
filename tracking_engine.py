 """
Lightweight multi-object tracker (IoU + centroid matching, no extra dependencies).

Why not ByteTrack/DeepSORT? On an 8 GB CPU-only laptop we want zero additional
model weights. This greedy IoU tracker is sufficient for stable track IDs at the
~5 FPS analysis rate used here, and it keeps per-track history needed by the
heuristic safety rules (dwell time, aspect-ratio persistence).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

from src.detection_engine import Detection


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


@dataclass
class Track:
    track_id: int
    label: str
    box: tuple[float, float, float, float]
    confidence: float
    first_seen: float
    last_seen: float
    hits: int = 1
    missed: int = 0
    history: list[tuple[float, tuple[float, float, float, float]]] = field(default_factory=list)
    # State used by heuristics
    horizontal_since: Optional[float] = None
    unattended_since: Optional[float] = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen


class Tracker:
    """Greedy IoU tracker with a short memory for dropped detections."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 8, history_len: int = 30):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.history_len = history_len
        self._ids = itertools.count(1)
        self.tracks: dict[int, Track] = {}

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, detections: list[Detection], ts: Optional[float] = None) -> list[Track]:
        ts = ts if ts is not None else time.time()
        # Build all (iou, track, det) candidates of the same label, best first.
        pairs = []
        for tid, tr in self.tracks.items():
            for di, det in enumerate(detections):
                if det.label != tr.label:
                    continue
                score = iou(tr.box, det.box)
                if score >= self.iou_threshold:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for _, tid, di in pairs:
            if tid in matched_t or di in matched_d:
                continue
            matched_t.add(tid)
            matched_d.add(di)
            tr, det = self.tracks[tid], detections[di]
            tr.box, tr.confidence = det.box, det.confidence
            tr.last_seen = ts
            tr.hits += 1
            tr.missed = 0
            tr.history.append((ts, det.box))
            if len(tr.history) > self.history_len:
                tr.history.pop(0)
            det.track_id = tid

        for di, det in enumerate(detections):
            if di in matched_d:
                continue
            tid = next(self._ids)
            tr = Track(tid, det.label, det.box, det.confidence, ts, ts)
            tr.history.append((ts, det.box))
            self.tracks[tid] = tr
            det.track_id = tid
            matched_t.add(tid)

        for tid in list(self.tracks):
            if tid not in matched_t:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]

        return [t for t in self.tracks.values() if t.missed == 0]

    def active(self, label: Optional[str] = None) -> list[Track]:
        return [t for t in self.tracks.values()
                if t.missed == 0 and (label is None or t.label == label)]
