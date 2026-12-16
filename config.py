"""
SENTINEL AI - central configuration.

Everything tunable lives here. Runtime-editable values (thresholds, etc.) are
persisted in the SQLite `settings` table and override these defaults; see
src/database.py (get_setting / set_setting).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
# SENTINEL_HOME relocates all writable folders (used by the test-suite).
_HOME = Path(os.environ.get("SENTINEL_HOME", BASE_DIR))
DATA_DIR = _HOME / "data"
MODELS_DIR = BASE_DIR / "models"
EVIDENCE_DIR = _HOME / "evidence"
REPORTS_DIR = _HOME / "reports"
LOGS_DIR = _HOME / "logs"
DB_PATH = Path(os.environ.get("SENTINEL_DB", DATA_DIR / "sentinel.db"))

for _d in (DATA_DIR, MODELS_DIR, EVIDENCE_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

APP_NAME = "SENTINEL AI"
APP_TAGLINE = "Intelligent Public Safety Monitoring & Response System"
APP_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Detection (CPU-optimised defaults)
# --------------------------------------------------------------------------- #
# yolov8n / yolo11n are the lightest general-purpose models (~6 MB).
# "ensemble" = run every model listed in MODEL_PROFILES below together (recommended).
# Or set a single file name (e.g. "yolov8n.pt") to run just that one model.
DEFAULT_MODEL = os.environ.get("SENTINEL_MODEL", "ensemble")
ENSEMBLE_NAME = "ensemble"

# Models that make up the ensemble. All files live in models/.
#   file    : weights file name inside models/ (missing optional files are skipped)
#   aliases : rename the model's raw class names, e.g. your gun model only outputs class "0"
#   keep    : if set, only these (renamed) classes are kept - hides irrelevant COCO labels
#   conf    : per-model confidence FLOOR (lower of this and the global slider is used)
MODEL_PROFILES = [
    {"file": "yolov8n_best.pt", "aliases": {"0": "gun"}, "keep": ["gun"], "conf": 0.25,
     "note": "custom weapon model (single class '0' = gun)"},
    {"file": "sharp_objects.pt", "aliases": {"0": "knife", "1": "scissors"}, "keep": ["knife", "scissors"],
     "optional": True, "conf": 0.30,
     "note": "OPTIONAL dedicated knife+scissors model - train it with tools/train_sharp_model.py"},
    {"file": "yolov8n.pt", "aliases": {},
     "keep": ["person", "knife", "scissors", "backpack", "handbag", "suitcase"],
     "note": "COCO: person, knife, scissors, bags"},
    {"file": "fire_smoke.pt", "aliases": {"0": "smoke", "1": "fire"}, "keep": ["fire", "smoke"],
     "optional": True, "note": "OPTIONAL trained fire/smoke model - drop it into models/ to use it"},
]

# Colour + motion fire/smoke heuristic (used in addition to any fire_smoke.pt model).
# It is a heuristic, NOT a trained model: always reviewed by a human, never auto-verified.
FIRE_SMOKE_HEURISTIC = os.environ.get("SENTINEL_FIRE_HEURISTIC", "1") != "0"
INFERENCE_IMGSZ = 320          # small input = fast on CPU (try 416 / 480 if CPU allows)
PROCESS_WIDTH = 640            # frames are downscaled to this width before processing
TARGET_PROCESS_FPS = 5         # per-camera analysis rate (video capture continues at native rate)
DEFAULT_CONFIDENCE = 0.40
TORCH_THREADS = 4              # limit CPU threads so the UI stays responsive
MAX_CAMERAS = 4                # 8 GB RAM guidance

# --------------------------------------------------------------------------- #
# Honest separation: general object detection vs. safety-event classification
# --------------------------------------------------------------------------- #
# A COCO-trained YOLO model only knows 80 generic classes. It has NO classes for
# fire, smoke, fights, weapons-in-hand, or medical emergencies. Those event
# types therefore need either (a) a specialised custom model dropped into
# models/, or (b) a clearly-labelled heuristic built on generic detections.
#
# Each safety event below declares its `method`:
#   "heuristic"    - rule over generic COCO detections (works out of the box)
#   "custom_model" - requires a specialised model whose class names match
#                    `custom_classes`; inactive until such a model is loaded.
SAFETY_EVENTS = {
    "Weapon (Gun) Detected": {
        "method": "custom_model",
        "description": "Custom-trained weapon model (models/yolov8n_best.pt, class 'gun') detects a firearm. "
                       "Always requires human review (toy / lighter / look-alike guns are possible).",
        "custom_classes": ["gun"],
        "severity": "Critical",
    },
    "Crowd Congestion": {
        "method": "heuristic",
        "description": "Person count in a camera view exceeds a configurable limit.",
        "source_classes": ["person"],
        "severity": "Medium",
    },
    "Unattended Baggage": {
        "method": "heuristic",
        "description": "Bag-like object with no person nearby for a sustained period.",
        "source_classes": ["backpack", "handbag", "suitcase"],
        "severity": "High",
    },
    "Possible Fall / Person Down": {
        "method": "heuristic",
        "description": "Tracked person whose box turns horizontal (width >> height) and stays so. "
                       "Heuristic only: NOT a medical diagnosis.",
        "source_classes": ["person"],
        "severity": "High",
    },
    "Sharp Object Detected": {
        "method": "heuristic",
        "description": "COCO 'knife' / 'scissors' class detected. High false-positive risk; "
                       "always requires human review.",
        "source_classes": ["knife", "scissors"],
        "severity": "High",
    },
    "Fire / Smoke": {
        "method": "heuristic + optional custom_model",
        "description": "Built-in colour + flicker/motion heuristic for fire and smoke, plus an optional "
                       "trained model (models/fire_smoke.pt). Heuristic = high false-positive risk, "
                       "always requires human review.",
        "custom_classes": ["fire", "smoke"],
        "severity": "Critical",
    },
}

# Thresholds editable in Settings -> persisted in DB
DEFAULT_SETTINGS = {
    "confidence": DEFAULT_CONFIDENCE,
    "crowd_limit": 8,                 # persons in frame
    "baggage_seconds": 15.0,          # unattended duration before candidate
    "baggage_person_distance_px": 140,
    "fall_aspect_ratio": 1.2,         # w/h of person box considered "horizontal"
    "fall_seconds": 4.0,
    "verify_window_frames": 10,       # sliding window (analysed frames)
    "verify_min_hits": 6,             # hits required inside window
    "verify_min_avg_conf": 0.45,      # mean confidence required to verify
    "review_conf_floor": 0.30,        # below this mean confidence -> review queue
    "dedup_cooldown_s": 60,           # suppress duplicate incidents for same cam+category
    "active_model": DEFAULT_MODEL,
    "process_fps": TARGET_PROCESS_FPS,
    "imgsz": INFERENCE_IMGSZ,
    "evidence_retention_days": 30,
}

# --------------------------------------------------------------------------- #
# Incident lifecycle
# --------------------------------------------------------------------------- #
INCIDENT_STATUSES = ["New", "Under Review", "Verified", "Assigned", "Resolved", "False Positive"]
VERIFICATION_STATES = ["Unverified", "Auto-Verified", "Human-Verified", "Rejected"]

# Allowed status transitions (enforced by IncidentManager)
STATUS_TRANSITIONS = {
    "New": ["Under Review", "Verified", "False Positive"],
    "Under Review": ["Verified", "False Positive"],
    "Verified": ["Assigned", "Resolved", "False Positive"],
    "Assigned": ["Resolved", "Verified"],
    "Resolved": [],
    "False Positive": ["Under Review"],
}

# --------------------------------------------------------------------------- #
# Response routing (editable in Settings; persisted in DB)
# --------------------------------------------------------------------------- #
DEFAULT_ROUTING = {
    "Weapon (Gun) Detected": "Security Control Room",
    "Possible Fall / Person Down": "Medical Response Team",
    "Fire / Smoke": "Fire Safety Department",
    "Crowd Congestion": "Campus / Facility Management",
    "Unattended Baggage": "Security Control Room",
    "Sharp Object Detected": "Security Control Room",
}
FALLBACK_DEPARTMENT = "Security Control Room"
DEPARTMENTS = [
    "Medical Response Team",
    "Fire Safety Department",
    "Campus / Facility Management",
    "Security Control Room",
]

# --------------------------------------------------------------------------- #
# UI theme
# --------------------------------------------------------------------------- #
THEME = {
    "bg": "#0A1220",
    "panel": "#101A2B",
    "panel_alt": "#0D1524",
    "border": "#1E2D45",
    "cyan": "#22D3EE",
    "cyan_dim": "#0E7490",
    "red": "#F43F5E",
    "amber": "#F59E0B",
    "green": "#10B981",
    "text": "#E2E8F0",
    "muted": "#8A9BB5",
}
SEVERITY_COLORS = {
    "Critical": "#F43F5E",
    "High": "#FB923C",
    "Medium": "#22D3EE",
    "Low": "#64748B",
}
