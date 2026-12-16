import time

import numpy as np
import pytest

import config
from src import database as db
from src import evidence_manager as ev
from src import incident_manager as im
from src import response_router as router
from src.detection_engine import CandidateEvent, Detection, SafetyEventClassifier
from src.event_verification import EventVerifier
from src.tracking_engine import Tracker, iou

S = dict(config.DEFAULT_SETTINGS)


def cand(cat="Crowd Congestion", key="crowd", conf=0.8, review=False):
    return CandidateEvent(cat, key, conf, (0, 0, 10, 10), "CAM-T", time.time(), requires_review=review)


# ---------------- tracker ----------------
def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_tracker_keeps_ids_and_creates_new():
    t = Tracker()
    d1 = [Detection("person", .9, (10, 10, 50, 100))]
    t.update(d1, 0.0)
    tid = d1[0].track_id
    d2 = [Detection("person", .9, (14, 10, 54, 100)), Detection("person", .8, (300, 10, 340, 100))]
    t.update(d2, 0.2)
    assert d2[0].track_id == tid and d2[1].track_id != tid


def test_tracker_drops_stale_tracks():
    t = Tracker(max_missed=2)
    t.update([Detection("person", .9, (0, 0, 10, 10))], 0)
    for i in range(4):
        t.update([], i)
    assert not t.tracks


# ---------------- verification ----------------
def test_single_detection_never_verifies():
    v = EventVerifier("CAM-T")
    assert v.update([cand()], time.time(), S) == []


def test_verifies_after_consistent_frames_once():
    v = EventVerifier("CAM-T")
    out = []
    for i in range(20):
        out += v.update([cand()], time.time(), S)
    assert [o.kind for o in out] == ["verified"]          # fires exactly once


def test_flickering_detection_does_not_verify():
    v = EventVerifier("CAM-T")
    out = []
    for i in range(30):
        out += v.update([cand()] if i % 3 == 0 else [], time.time(), S)
    assert out == []


def test_high_fp_category_goes_to_review_not_incident():
    v = EventVerifier("CAM-T")
    out = []
    for _ in range(12):
        out += v.update([cand("Sharp Object Detected", "sharp-1", review=True)], time.time(), S)
    assert [o.kind for o in out] == ["review"]


def test_low_confidence_goes_to_review_and_very_low_discarded():
    v = EventVerifier("CAM-T")
    out = []
    for _ in range(12):
        out += v.update([cand(conf=0.38)], time.time(), S)
    assert out[0].kind == "review"
    v2 = EventVerifier("CAM-T")
    out2 = []
    for _ in range(12):
        out2 += v2.update([cand(conf=0.2)], time.time(), S)
    assert out2[0].kind == "discarded_low_conf"


def test_duplicate_suppression_within_cooldown():
    v = EventVerifier("CAM-T")
    now = time.time()
    out = []
    for _ in range(12):
        out += v.update([cand(key="a")], now, S)
    for _ in range(12):                                     # same category, different key
        out += v.update([cand(key="b")], now + 5, S)
    kinds = [o.kind for o in out]
    assert kinds.count("verified") == 1 and "suppressed_duplicate" in kinds


# ---------------- safety classifier ----------------
def test_crowd_rule():
    c = SafetyEventClassifier("CAM-T")
    t = Tracker()
    dets = [Detection("person", .8, (i * 40, 10, i * 40 + 30, 90)) for i in range(10)]
    tracks = t.update(dets, 0.0)
    cands = c.evaluate(tracks, dets, 0.0, {**S, "crowd_limit": 8})
    assert any(x.category == "Crowd Congestion" for x in cands)


def test_fire_requires_custom_model_class():
    c = SafetyEventClassifier("CAM-T")
    t = Tracker()
    generic = [Detection("person", .9, (0, 0, 30, 90))]
    assert not any(x.category == "Fire / Smoke" for x in c.evaluate(t.update(generic, 0), generic, 0, S))
    fire = [Detection("fire", .9, (0, 0, 30, 90))]
    assert any(x.category == "Fire / Smoke" for x in c.evaluate(t.update(fire, 1), fire, 1, S))


def test_unattended_baggage_rule():
    c, t = SafetyEventClassifier("CAM-T"), Tracker()
    s = {**S, "baggage_seconds": 5.0}
    found = False
    for i in range(12):
        ts = i * 1.0
        dets = [Detection("backpack", .9, (500, 300, 530, 330))]
        found |= any(x.category == "Unattended Baggage" for x in c.evaluate(t.update(dets, ts), dets, ts, s))
    assert found


# ---------------- incidents ----------------
def test_incident_lifecycle_and_history():
    iid = im.create_incident("Crowd Congestion", "CAM-T", 0.8)
    assert iid.startswith("INC-")
    assert im.get(iid)["department"] == "Campus / Facility Management"
    im.set_status(iid, "Under Review", "op")
    im.set_status(iid, "Verified", "op")
    assert im.get(iid)["verification_status"] == "Human-Verified"
    with pytest.raises(im.InvalidTransition):
        im.set_status(iid, "New", "op")
    h = im.actions(iid)
    assert len(h) >= 3


def test_unique_incident_ids():
    ids = {im.create_incident("Crowd Congestion", "CAM-T", 0.8) for _ in range(5)}
    assert len(ids) == 5


# ---------------- routing / dispatch safety ----------------
def test_dispatch_requires_verified_and_operator():
    iid = im.create_incident("Possible Fall / Person Down", "CAM-T", 0.8)
    assert im.get(iid)["department"] == "Medical Response Team"
    did = router.propose_dispatch(iid)
    assert router.propose_dispatch(iid) == did              # idempotent
    with pytest.raises(ValueError):
        router.approve(did, "op")                           # not yet verified
    im.set_status(iid, "Verified", "op")
    with pytest.raises(ValueError):
        router.approve(did, "  ")                           # operator required
    router.approve(did, "op")
    assert im.get(iid)["status"] == "Assigned"
    assert db.query_one("SELECT status FROM dispatches WHERE id=?", (did,))["status"] == "Approved (Simulated)"


def test_routing_is_configurable():
    router.set_route("Crowd Congestion", "Security Control Room")
    assert router.department_for("Crowd Congestion") == "Security Control Room"
    with pytest.raises(ValueError):
        router.set_route("Crowd Congestion", "Made-up Dept")


def test_review_confirm_and_dismiss():
    for cat in ("Sharp Object Detected", "Possible Fall / Person Down"):
        db.execute("INSERT INTO review_queue(ts,camera_id,category,avg_conf,hits,reason) VALUES(?,?,?,?,?,?)",
                   (db.now_iso(), "CAM-T", cat, .5, 7, "t"))
    iid = im.confirm_review(1, "op")
    assert im.get(iid)["status"] == "Verified"
    im.dismiss_review(2, "op")
    with pytest.raises(ValueError):
        im.dismiss_review(2, "op")


# ---------------- evidence ----------------
def test_evidence_integrity_and_access_log():
    frame = np.zeros((360, 640, 3), np.uint8)
    eid, path = ev.save_snapshot(frame, "CAM-T", caption="x")
    assert ev.verify_integrity(eid)[0]
    assert ev.read_bytes(eid, "tester") is not None
    with open(path, "ab") as f:
        f.write(b"tamper")
    assert not ev.verify_integrity(eid)[0]
    actions = [r["action"] for r in ev.access_log(eid)]
    assert "created" in actions and "viewed" in actions and any("MISMATCH" in a for a in actions)


def test_evidence_path_traversal_blocked():
    db.execute("INSERT INTO evidence(path,ts) VALUES(?,?)", ("/etc/hostname", db.now_iso()))
    assert ev.read_bytes(1) is None
