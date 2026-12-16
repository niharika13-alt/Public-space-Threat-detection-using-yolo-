"""Generate a SYNTHETIC test video (no real people) for the 'CCTV video file' camera type.

    python tools/make_sample_video.py --scenario crowd --seconds 40 --out data/sample_crowd.mp4

Scenarios: mixed | normal | baggage | crowd | fall
NOTE: YOLO is trained on real photos, so it will not recognise these cartoon figures.
Use your own CONSENTED footage to see real YOLO detections; this file is only for
exercising the file-input / reconnect / looping code path.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.camera_manager import SIM_SCENARIOS, render_sim_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default="crowd", choices=SIM_SCENARIOS)
ap.add_argument("--seconds", type=int, default=30)
ap.add_argument("--out", default="data/sample.mp4")
a = ap.parse_args()

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 360))
for i in range(a.seconds * 15):
    vw.write(render_sim_frame(a.scenario, i / 15)[0])
vw.release()
print(f"Wrote {out} ({a.seconds}s, scenario={a.scenario})")
