"""Process-wide service container shared by every Streamlit page (and rerun)."""
from __future__ import annotations

import logging
import logging.handlers
from dataclasses import dataclass

import streamlit as st

import config
from src import database as db
from src.camera_manager import CameraManager
from src.pipeline import PipelineService


def _setup_logging() -> None:
    root = logging.getLogger()
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(config.LOGS_DIR / "sentinel.log", maxBytes=2_000_000,
                                              backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)


@dataclass
class Services:
    cameras: CameraManager
    pipeline: PipelineService


@st.cache_resource(show_spinner=False)
def get_services() -> Services:
    _setup_logging()
    db.init_db()
    cams = CameraManager()
    cams.seed_defaults()
    return Services(cams, PipelineService(cams))
