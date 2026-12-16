import time
from datetime import date
from pathlib import Path

import pytest

import config
from src import analytics_engine as an
from src import database as db
from src import demo_data
from src.camera_manager import CameraManager, SIM_SCENARIOS, render_sim_frame
from src.pipeline import PipelineService


def test_sim_frames_render():
    for sc in SIM_SCENARIOS:
        frame, objs = render_sim_frame(sc, 20.0)
        assert frame.shape == (360, 640, 3) and isinstance(objs, list)


def test_camera_validation():
    cm = CameraManager()
    with pytest.raises(ValueError):
        cm.add_camera("", "simulated", "mixed")
    with pytest.raises(ValueError):
        cm.add_camera("x", "file", "/no/such/file.mp4")
    with pytest.raises(ValueError):
        cm.add_camera("x", "webcam", "abc")
    with pytest.raises(ValueError):
        cm.add_camera("x", "rtsp", "ftp://nope")
    assert cm.add_camera("ok", "simulated", "crowd") == "CAM-01"


def test_camera_reconnect_on_bad_source():
    cm = CameraManager()
    db.execute("INSERT INTO cameras(id,name,kind,source,location,enabled,created_at) VALUES(?,?,?,?,?,?,?)",
               ("CAM-X", "bad", "file", "/definitely/missing.mp4", "", 1, db.now_iso()))
    s = cm.start("CAM-X")
    time.sleep(2.5)
    assert s.status in ("error", "reconnecting") and s.reconnects >= 1 and s.last_error
    cm.stop("CAM-X")                                         # stops cleanly, no hang
    assert s.status == "stopped"


def test_end_to_end_pipeline_creates_verified_incident():
    for k, v in dict(process_fps=15, crowd_limit=8).items():
        db.set_setting(k, v)
    cm = CameraManager()
    cid = cm.add_camera("crowd test", "simulated", "crowd")
    pl = PipelineService(cm)
    pl.start_camera(cid)
    try:
        deadline = time.time() + 40
        while time.time() < deadline and not db.query("SELECT 1 FROM incidents"):
            time.sleep(0.5)
    finally:
        pl.stop_all()
    rows = db.query("SELECT * FROM incidents")
    assert rows, "pipeline never produced an incident"
    inc = rows[0]
    assert inc["category"] == "Crowd Congestion" and inc["source"] == "demo"    # simulated source flagged
    assert inc["verification_status"] == "Auto-Verified"
    assert Path(inc["evidence_path"]).exists()
    assert db.query_one("SELECT 1 FROM dispatches WHERE incident_id=? AND status='Pending Approval'", (inc["id"],))
    assert db.query_one("SELECT COUNT(*) n FROM incident_actions WHERE incident_id=?", (inc["id"],))["n"] >= 2
    assert db.query_one("SELECT COUNT(*) n FROM detections")["n"] > 0


def test_demo_seed_analytics_and_pdf():
    n = demo_data.seed_demo_incidents(14)
    assert n == 14
    k = an.kpis()
    assert k["total_incidents"] == 14 and k["review_pending"] == 2
    assert an.kpis(sources=("live",))["total_incidents"] == 0             # demo excluded
    assert not an.incident_distribution().empty
    assert an.incidents_by_day(7)["incidents"].sum() >= 1
    pdf = an.build_pdf_report("weekly", date.today())
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    csv = an.export_csv(an.camera_activity(), "cams")
    assert csv.exists()
    assert db.wipe_demo_data() == 14
    assert an.kpis()["total_incidents"] == 0


def test_fp_rate_is_none_without_reviews():
    assert an.kpis()["false_positive_rate"] is None


# ------------------------------ Streamlit UI ------------------------------
PAGES = ["overview", "live_monitoring", "cameras", "analytics", "incidents",
         "evidence", "response_center", "reports", "settings", "upload_analysis"]


def _page_script(mod):
    import importlib
    import streamlit as st
    from dashboard import theme
    from dashboard.context import get_services
    theme.inject_css()
    st.session_state.setdefault("operator", "Tester")
    st.session_state.setdefault("include_demo", True)
    importlib.import_module(f"dashboard.{mod}").render(get_services())


@pytest.mark.parametrize("mod", PAGES)
def test_every_page_renders_empty_and_with_demo_data(mod):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_page_script, args=(mod,), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    demo_data.seed_demo_incidents(14)
    at = AppTest.from_function(_page_script, args=(mod,), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]


def test_main_app_boots():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(config.BASE_DIR / "app.py")), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
