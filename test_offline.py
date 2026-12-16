from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from src import database as db
from src import offline_analysis as oa
from src.detection_engine import Detection
from src.camera_manager import render_sim_frame


class StubDetector:
    """Returns a fixed list of detections for every frame."""
    ready = True

    def __init__(self, dets):
        self._dets = dets

    def detect(self, packet, confidence=0.4):
        return [Detection(d.label, d.confidence, d.box) for d in self._dets if d.confidence >= confidence]


def _png(frame=None) -> bytes:
    frame = frame if frame is not None else np.zeros((360, 640, 3), np.uint8)
    return cv2.imencode(".png", frame)[1].tobytes()


def _video(tmp_path: Path, seconds=12, fps=15) -> str:
    p = str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(seconds * fps):
        vw.write(render_sim_frame("normal", i / fps)[0])
    vw.release()
    return p


def test_bad_image_is_rejected_cleanly():
    with pytest.raises(ValueError):
        oa.analyze_image(b"not an image", "x.png", StubDetector([]), 0.4)


def test_image_crowd_candidate_and_hints():
    persons = [Detection("person", 0.9, (i * 50, 100, i * 50 + 30, 190)) for i in range(10)]
    lying = Detection("person", 0.8, (100, 250, 220, 290))            # horizontal box
    bag = Detection("backpack", 0.85, (580, 300, 620, 340))           # far from everybody
    r = oa.analyze_image(_png(), "t.png", StubDetector(persons + [lying, bag]), 0.4,
                         {**config.DEFAULT_SETTINGS, "crowd_limit": 8})
    kinds = {(f.category, f.kind) for f in r.findings}
    assert ("Crowd Congestion", "candidate") in kinds
    assert ("Possible Fall / Person Down", "hint") in kinds
    assert ("Unattended Baggage", "hint") in kinds
    assert r.annotated_rgb.shape[2] == 3


def test_image_with_nothing_has_no_findings():
    r = oa.analyze_image(_png(), "t.png", StubDetector([Detection("person", .9, (10, 10, 40, 100))]), 0.4)
    assert r.findings == []


def test_video_verifies_crowd_with_video_time(tmp_path):
    persons = [Detection("person", 0.9, (i * 50, 100, i * 50 + 30, 190)) for i in range(10)]
    out = str(tmp_path / "ann.mp4")
    r = oa.analyze_video(_video(tmp_path), "v.mp4", StubDetector(persons), 0.4, sample_fps=5, max_seconds=30,
                         settings={**config.DEFAULT_SETTINGS, "crowd_limit": 8}, out_path=out)
    assert [f.kind for f in r.findings if f.category == "Crowd Congestion"] == ["verified"]   # once only
    assert r.frames_analysed >= 50 and r.label_counts["person"] >= 500
    assert r.out_path and Path(out).stat().st_size > 1000
    assert r.preview_frames


def test_video_respects_max_seconds_and_stop(tmp_path):
    p = _video(tmp_path, seconds=12)
    r = oa.analyze_video(p, "v.mp4", StubDetector([]), 0.4, sample_fps=5, max_seconds=4)
    assert r.analysed_s <= 4.3
    r2 = oa.analyze_video(p, "v.mp4", StubDetector([]), 0.4, sample_fps=5, should_stop=lambda: True)
    assert r2.frames_analysed == 0


def test_video_bad_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"garbage")
    with pytest.raises(ValueError):
        oa.analyze_video(str(bad), "bad.mp4", StubDetector([]), 0.4)


def test_save_findings_routes_correctly(tmp_path):
    persons = [Detection("person", 0.9, (i * 50, 100, i * 50 + 30, 190)) for i in range(10)]
    r = oa.analyze_video(_video(tmp_path), "my video!.mp4", StubDetector(persons), 0.4, sample_fps=5,
                         max_seconds=30, settings={**config.DEFAULT_SETTINGS, "crowd_limit": 8})
    made = oa.save_findings(r.findings, "my video!.mp4", "tester")
    assert made["incidents"] == 1 and made["reviews"] == 0
    inc = db.query_one("SELECT * FROM incidents")
    assert inc["camera_id"] == "UPLOAD" and inc["source"] == "live" and "[UPLOAD]" in inc["notes"]
    assert Path(inc["evidence_path"]).exists()
    # dispatch only proposed, never auto-approved
    assert db.query_one("SELECT status FROM dispatches")["status"] == "Pending Approval"
    # image findings go to the review queue
    img = oa.analyze_image(_png(), "a.png", StubDetector([Detection("knife", .9, (10, 10, 60, 40))]), 0.4)
    assert oa.save_findings(img.findings, "a.png", "tester")["reviews"] == 1
    assert db.query_one("SELECT COUNT(*) n FROM review_queue")["n"] == 1


@pytest.mark.skipif(not (config.MODELS_DIR / "yolov8n.pt").exists(), reason="yolov8n.pt not present")
def test_real_yolo_on_real_photo():
    import matplotlib
    from src.detection_engine import YoloDetector
    photo = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    det = YoloDetector("yolov8n.pt", 320)
    r = oa.analyze_image(photo.read_bytes(), "photo.jpg", det, 0.4)
    assert any(d.label == "person" for d in r.detections), [(d.label, d.confidence) for d in r.detections]


# --------------------------------------------------------------------------- #
# Multi-model ensemble (gun / COCO / fire-smoke heuristic)
# --------------------------------------------------------------------------- #
def test_gun_detection_becomes_gun_candidate():
    from src.detection_engine import SafetyEventClassifier
    from src.tracking_engine import Tracker
    gun = [Detection("gun", 0.6, (10, 10, 80, 90))]
    c = SafetyEventClassifier("T")
    cands = c.evaluate(Tracker().update(gun, 0.0), gun, 0.0, db.all_settings())
    g = [x for x in cands if x.category == "Weapon (Gun) Detected"]
    assert g and g[0].requires_review


def test_ensemble_runs_gun_model_and_renames_class0(tmp_path):
    import cv2
    from src.detection_engine import CompositeDetector, FramePacket
    if not (config.MODELS_DIR / "yolov8n_best.pt").exists():
        pytest.skip("custom gun model not present")
    det = CompositeDetector(320)
    det.load()
    names = {n for m in det.members for n in m.class_names.values()}
    assert "gun" in names and "0" not in names
    assert any(m.model_name == "fire-smoke-heuristic" for m in det.members)
    det.detect(FramePacket(np.zeros((240, 320, 3), np.uint8), 0.0, 1, "T"), 0.4)   # runs without error


def test_fire_heuristic_flags_flicker_but_not_static_orange():
    import cv2
    from src.detection_engine import FireSmokeHeuristic, FramePacket
    rng = np.random.default_rng(0)
    h, hits = FireSmokeHeuristic(), 0
    for k in range(8):
        f = np.full((360, 640, 3), (30, 30, 35), np.uint8)
        for _ in range(6):
            cx, cy, r = int(320 + rng.integers(-40, 40)), int(250 + rng.integers(-30, 30)), int(rng.integers(35, 70))
            cv2.circle(f, (cx, cy), r, (0, 110, 255), -1)
            cv2.circle(f, (cx, cy), r // 2, (120, 230, 255), -1)
        hits += any(d.label == "fire" for d in h.detect(FramePacket(f, k * 0.2, k + 1, "F"), 0.4))
    assert hits >= 6
    h2, wall = FireSmokeHeuristic(), np.full((360, 640, 3), (30, 30, 35), np.uint8)
    cv2.rectangle(wall, (200, 100), (450, 300), (0, 140, 255), -1)
    later = [any(d.label == "fire" for d in h2.detect(FramePacket(wall, k * 0.2, k + 1, "O"), 0.4)) for k in range(1, 6)]
    assert not any(later[1:])          # static orange object is never fire once motion history exists


def test_dedupe_same_label_overlap_keeps_best():
    from src.detection_engine import _dedupe
    a, b = Detection("knife", .5, (10, 10, 60, 60)), Detection("knife", .8, (12, 12, 62, 62))
    c = Detection("scissors", .4, (12, 12, 62, 62))
    out = _dedupe([a, b, c])
    assert len(out) == 2 and out[0].confidence == .8 and {d.label for d in out} == {"knife", "scissors"}


def test_sharp_training_merge_remaps_classes(tmp_path):
    import sys
    sys.path.insert(0, str(Path(config.BASE_DIR) / "tools"))
    import train_sharp_model as tsm
    src = tmp_path / "ds"
    (src / "train" / "images").mkdir(parents=True)
    (src / "train" / "labels").mkdir(parents=True)
    (src / "data.yaml").write_text("names: ['Pen', 'Knives', 'Scissor']\n")
    for n, lab in (("a", "1 .5 .5 .2 .2\\n0 .1 .1 .1 .1"), ("b", "2 .5 .5 .3 .3"), ("c", "0 .5 .5 .3 .3")):
        cv2.imwrite(str(src / "train" / "images" / f"{n}.jpg"), np.zeros((32, 32, 3), np.uint8))
        (src / "train" / "labels" / f"{n}.txt").write_text(lab.replace("\\n", "\n"))
    out = tmp_path / "out"
    counts = tsm.merge_dataset(src, out, "t")
    assert counts == {"train": 2}                        # 'c' only had a Pen -> skipped
    assert (out / "labels" / "train" / "t_a.txt").read_text().strip() == "0 .5 .5 .2 .2"
    assert (out / "labels" / "train" / "t_b.txt").read_text().strip().startswith("1 ")
