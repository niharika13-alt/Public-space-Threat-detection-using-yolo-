# 🛡 SENTINEL AI — Intelligent Public Safety Monitoring & Response System

CPU-friendly, multi-camera safety-monitoring platform: **YOLO detection → tracking → safety-event rules →
multi-frame verification → incident management → simulated, human-approved dispatch**, with an enterprise-style
Streamlit command-center dashboard, SQLite persistence, evidence handling and PDF/CSV reporting.

## Quick start (Windows 11, Python 3.11)

```bat
setup.bat      :: creates .venv, installs CPU PyTorch + requirements, runs the tests (once)
run.bat        :: starts the dashboard at http://localhost:8501
```
Manual equivalent:
```bat
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```
`models/yolov8n.pt` (6 MB) is included, so YOLO works offline. Other official weights download on first use.

## 5-minute demo script
1. **Overview → "Load synthetic demo data"** – 14 labelled-DEMO incidents fill every chart.
2. **Upload Analysis** – upload any consented image or video: YOLO boxes, object counts, safety findings,
   annotated download, and an explicit *Save* button (verified → incident, everything else → review queue).
3. **Live Monitoring → Start** the *Simulated Concourse* camera. Within ~30 s the scene's backpack is flagged
   (amber `n/N` progress while verifying) and becomes an incident; later a crowd / person-down appears
   (person-down goes to the **review queue**, by design).
4. **Incident Management** – open an incident: evidence, action history, status buttons, department, notes.
5. **Response Center** – dispatch is *Pending Approval*; verify the incident, then approve (simulated).
6. **Evidence Gallery** – verify SHA-256 hash, check the access log. **Historical Reports** – CSV + PDF export.
7. **Camera Management** – add your own consented video file / webcam / RTSP stream.

## Architecture
```
app.py  config.py  requirements.txt  setup.bat  run.bat
src/        database · detection_engine · tracking_engine · event_verification · incident_manager
            response_router · camera_manager · evidence_manager · analytics_engine · pipeline · offline_analysis · demo_data
dashboard/  overview · live_monitoring · upload_analysis · cameras · analytics · incidents · evidence · response_center
            reports · settings · theme (CSS) · context (service container)
tests/      44 tests (engine rules, lifecycle, safety guarantees, end-to-end pipeline, every UI page)
tools/      make_sample_video.py        models/ data/ evidence/ reports/ logs/
```
Each camera = 1 capture thread (always keeps only the newest frame → no backlog) + 1 analysis thread
(paced to ~5 FPS, 320 px inference). The UI only reads shared state, so Streamlit stays responsive.

## Upload Analysis (images & videos)
* **Image** – single frame: detections + safety *candidates* (crowd, sharp object, fire/smoke model) and weaker *hints*
  (horizontal person, bag far from people). A still image cannot be temporally verified, so nothing becomes an incident
  automatically; findings can be sent to the review queue.
* **Video** – full pipeline (tracking → rules → multi-frame verification) driven by **video time**, so "unattended for 15 s"
  means 15 s of footage. Options: analysis FPS, first N seconds, annotated MP4 export. Verified events can be saved as
  incidents (camera `UPLOAD`), review-category events go to the review queue; dispatch still needs human approval.

## What is real and what is simulated — please read
| Item | Status |
|---|---|
| YOLO object detection (webcam / video file / RTSP) | **Real** – default `ensemble`: custom **gun** model (`models/yolov8n_best.pt`, its class `0` is renamed `gun`) + COCO `yolov8n.pt` (person, knife, scissors, bags) |
| Weapon (gun) | **Real model**, but always sent to human review (toy / look-alike guns possible). Tuned on one sample video only |
| Crowd congestion, unattended baggage, person-down, sharp object | **Heuristic rules** on generic detections (documented in `config.SAFETY_EVENTS`); person-down & sharp-object always need human review |
| Fire / Smoke | **Heuristic** (colour + flicker/motion, `FireSmokeHeuristic`) – NOT a trained model, high false-positive risk, always human review, smoke needs video (not a still image). Drop a trained model named `models/fire_smoke.pt` (if its classes are unnamed numbers, `0=smoke, 1=fire` is assumed - edit `MODEL_PROFILES` in `config.py` if different; named classes like `fire`/`Smoke` work as they are) and it is used automatically alongside |
| "Simulated" camera + simulated detector | **Synthetic** scene with ground-truth boxes, labelled on-frame and DEMO in the DB |
| Dispatch | **Simulated** – nothing external is ever contacted; approval by a named operator on a *human-Verified* incident is required |
| Demo data | Tagged `source='demo'`, badge everywhere, removable in Settings |
| Metrics | All computed from SQLite; FP-rate shows **n/a** until a human has reviewed something |

Known limits: the fall detector is an aspect-ratio heuristic, not a medical assessment; evidence storage is
hash-verified and access-logged but not encrypted at rest (use BitLocker); no user login (operator name is typed).
Always use synthetic or consented footage.

## Tuning for an 8 GB / no-GPU laptop
Settings → Detection: inference size 256–320 px, analysis FPS 3–5, `yolov8n.pt`. Max 4 concurrent cameras
(`config.MAX_CAMERAS`). Measured in development: ~21 ms inference, ~5 FPS per camera.

## Tests
`python -m pytest tests -q` (uses an isolated temp database/evidence folder; never touches your data).

## Troubleshooting
- *Webcam not opening* – close other apps using it; try device index 1; use **Test** in Camera Management.
- *`DETECTOR UNAVAILABLE` banner* – torch/ultralytics import problem; reinstall CPU torch (see above).
- *Port busy* – `streamlit run app.py --server.port 8502`.
- Logs: `logs/sentinel.log` (also Settings → System & data → "Open log tail").


## Detection ensemble (what runs on every frame)
`config.MODEL_PROFILES` lists the models used when Settings → YOLO model = `ensemble` (default):
1. `yolov8n_best.pt` – custom weapon model → label `gun`
2. `sharp_objects.pt` – OPTIONAL dedicated knife+scissors model (train it with `tools/train_sharp_model.py` on Colab; classes 0=knife, 1=scissors). Much better than COCO for these two
2b. `yolov8n.pt` – COCO, filtered to person / knife / scissors / backpack / handbag / suitcase
3. `fire_smoke.pt` – optional trained fire/smoke model (e.g. best.pt from rabahdev/fire-smoke-yolov8n, renamed) (skipped if the file is missing)
4. Built-in fire/smoke colour+motion heuristic (disable with env `SENTINEL_FIRE_HEURISTIC=0`)

To add or rename a class from another custom model, add a profile with `aliases` (e.g. `{"0": "gun"}`).
