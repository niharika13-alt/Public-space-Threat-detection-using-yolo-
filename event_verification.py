"""
Multi-frame event verification engine.

A single-frame detection NEVER creates an incident. For each candidate event
(camera + category + key) we keep a sliding window of the last N analysed
frames and require:

  * temporal consistency : >= `verify_min_hits` hits inside `verify_window_frames`
  * confidence           : mean confidence >= `verify_min_avg_conf`
  * duplicate suppression: only one incident per camera+category per
                           `dedup_cooldown_s`, and a persisting event fires once
  * human review         : high-false-positive categories (requires_review) and
                           mid-confidence events go to the review queue instead of
                           becoming incidents automatically

Outcome kinds returned by `update()`:
  verified              -> create incident (status New, Auto-Verified)
  review                -> add to false-positive review queue
  suppressed_duplicate  -> logged only
  discarded_low_conf    -> logged only
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from src.detection_engine import CandidateEvent

log = logging.getLogger("sentinel.verify")


@dataclass
class _EventState:
    category: str
    key: str
    first_seen: float
    window: deque = field(default_factory=deque)     # of (hit: bool, conf: float)
    last_candidate: Optional[CandidateEvent] = None
    last_hit_ts: float = 0.0
    decided: Optional[str] = None                    # None | verified | review | duplicate | low_conf

    def hits(self) -> int:
        return sum(1 for h, _ in self.window if h)

    def avg_conf(self) -> float:
        confs = [c for h, c in self.window if h]
        return sum(confs) / len(confs) if confs else 0.0


@dataclass
class VerificationOutcome:
    kind: str
    candidate: CandidateEvent
    first_seen: float
    hits: int
    avg_conf: float
    reason: str = ""


class EventVerifier:
    """One instance per camera."""

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self._states: dict[tuple[str, str], _EventState] = {}
        self._last_incident_ts: dict[str, float] = {}     # category -> ts

    def reset(self) -> None:
        self._states.clear()

    # ------------------------------------------------------------------ #
    def update(self, candidates: list[CandidateEvent], ts: float,
               s: dict[str, Any]) -> list[VerificationOutcome]:
        window_n = int(s["verify_window_frames"])
        min_hits = int(s["verify_min_hits"])
        min_conf = float(s["verify_min_avg_conf"])
        floor = float(s["review_conf_floor"])
        cooldown = float(s["dedup_cooldown_s"])
        outcomes: list[VerificationOutcome] = []

        present = {(c.category, c.key): c for c in candidates}

        # new / existing candidates get a hit this frame
        for k, cand in present.items():
            st = self._states.get(k)
            if st is None:
                st = _EventState(cand.category, cand.key, first_seen=ts,
                                 window=deque(maxlen=window_n))
                self._states[k] = st
            if st.window.maxlen != window_n:                       # setting changed live
                st.window = deque(st.window, maxlen=window_n)
            st.window.append((True, cand.confidence))
            st.last_candidate, st.last_hit_ts = cand, ts

        # absent states get a miss
        for k, st in list(self._states.items()):
            if k in present:
                continue
            if st.window.maxlen != window_n:
                st.window = deque(st.window, maxlen=window_n)
            st.window.append((False, 0.0))
            # forget a state once the whole window is misses
            if len(st.window) >= window_n and st.hits() == 0:
                del self._states[k]

        # decisions
        for k, st in self._states.items():
            if st.decided is not None or st.last_candidate is None:
                continue
            if st.hits() < min_hits:
                continue
            cand = st.last_candidate
            avg = st.avg_conf()
            base = dict(candidate=cand, first_seen=st.first_seen, hits=st.hits(), avg_conf=avg)

            last_inc = self._last_incident_ts.get(st.category)
            if last_inc is not None and ts - last_inc < cooldown:
                st.decided = "duplicate"
                outcomes.append(VerificationOutcome(
                    "suppressed_duplicate", reason=f"within {cooldown:.0f}s cooldown", **base))
            elif avg < floor:
                st.decided = "low_conf"
                outcomes.append(VerificationOutcome(
                    "discarded_low_conf", reason=f"avg conf {avg:.2f} < floor {floor:.2f}", **base))
            elif cand.requires_review or avg < min_conf:
                st.decided = "review"
                why = ("high false-positive category - human review required"
                       if cand.requires_review else f"avg conf {avg:.2f} < {min_conf:.2f}")
                outcomes.append(VerificationOutcome("review", reason=why, **base))
                self._last_incident_ts[st.category] = ts
            else:
                st.decided = "verified"
                outcomes.append(VerificationOutcome(
                    "verified", reason=f"{st.hits()}/{len(st.window)} frames, avg conf {avg:.2f}", **base))
                self._last_incident_ts[st.category] = ts
        return outcomes

    # ------------------------------------------------------------------ #
    def snapshot(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        """State of every tracked candidate - shown live in the dashboard."""
        need = int(s["verify_min_hits"])
        out = []
        for st in self._states.values():
            out.append({
                "camera_id": self.camera_id,
                "category": st.category,
                "key": st.key,
                "hits": st.hits(),
                "needed": need,
                "window": len(st.window),
                "avg_conf": round(st.avg_conf(), 3),
                "state": st.decided or "building",
            })
        return out
