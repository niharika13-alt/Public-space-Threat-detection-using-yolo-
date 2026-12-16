 """
SQLite persistence layer.

Design notes
------------
* One short-lived connection per operation (safe across Streamlit reruns and
  the background worker threads). WAL mode lets readers and a writer coexist.
* A process-wide lock serialises writes to avoid "database is locked" errors.
* Every table is created idempotently by `init_db()`.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

import pandas as pd

import config

log = logging.getLogger("sentinel.db")
_write_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('webcam','file','simulated','rtsp')),
    source      TEXT NOT NULL,
    location    TEXT DEFAULT '',
    enabled     INTEGER DEFAULT 1,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS zones (
    id                  TEXT PRIMARY KEY,
    camera_id           TEXT NOT NULL,
    name                TEXT NOT NULL,
    zone_type           TEXT NOT NULL CHECK (
        zone_type IN ('crowd', 'clear_path', 'restricted')
    ),
    polygon             TEXT NOT NULL,
    capacity_limit      INTEGER DEFAULT 0,
    occupancy_seconds   INTEGER DEFAULT 5,
    enabled             INTEGER DEFAULT 1,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    FOREIGN KEY (camera_id) REFERENCES cameras(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_zones_camera
ON zones(camera_id);

CREATE INDEX IF NOT EXISTS idx_zones_enabled
ON zones(enabled);


CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    camera_id   TEXT NOT NULL,
    frame_no    INTEGER,
    label       TEXT NOT NULL,
    confidence  REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    track_id    INTEGER
);
CREATE INDEX IF NOT EXISTS idx_det_ts  ON detections(ts);
CREATE INDEX IF NOT EXISTS idx_det_cam ON detections(camera_id);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    camera_id   TEXT NOT NULL,
    category    TEXT NOT NULL,
    outcome     TEXT NOT NULL,          -- verified | review | suppressed_duplicate | expired
    avg_conf    REAL,
    hits        INTEGER,
    incident_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_evt_ts ON events(ts);

CREATE TABLE IF NOT EXISTS incidents (
    id                  TEXT PRIMARY KEY,
    category            TEXT NOT NULL,
    camera_id           TEXT NOT NULL,
    detected_at         TEXT NOT NULL,
    verified_at         TEXT,
    resolved_at         TEXT,
    confidence          REAL NOT NULL,
    severity            TEXT DEFAULT 'Medium',
    status              TEXT NOT NULL DEFAULT 'New',
    verification_status TEXT NOT NULL DEFAULT 'Unverified',
    department          TEXT,
    evidence_path       TEXT,
    source              TEXT NOT NULL DEFAULT 'live',   -- live | demo
    notes               TEXT DEFAULT '',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inc_det ON incidents(detected_at);

CREATE TABLE IF NOT EXISTS incident_actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT NOT NULL,
    ts          TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    details     TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_act_inc ON incident_actions(incident_id);

CREATE TABLE IF NOT EXISTS evidence (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT,
    camera_id   TEXT,
    path        TEXT NOT NULL,
    sha256      TEXT,
    size_bytes  INTEGER,
    ts          TEXT NOT NULL,
    source      TEXT DEFAULT 'live'
);

CREATE TABLE IF NOT EXISTS evidence_access_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    evidence_id INTEGER,
    ts          TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dispatches (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id  TEXT NOT NULL,
    department   TEXT NOT NULL,
    ts           TEXT NOT NULL,
    status       TEXT NOT NULL,   -- Pending Approval | Approved (Simulated) | Rejected
    message      TEXT,
    decided_by   TEXT,
    decided_at   TEXT
);

CREATE TABLE IF NOT EXISTS review_queue (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    camera_id    TEXT NOT NULL,
    category     TEXT NOT NULL,
    avg_conf     REAL,
    hits         INTEGER,
    reason       TEXT,
    status       TEXT NOT NULL DEFAULT 'Pending',  -- Pending | Confirmed | Dismissed
    evidence_path TEXT,
    reviewed_by  TEXT,
    reviewed_at  TEXT,
    incident_id  TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    camera_id  TEXT NOT NULL,
    fps        REAL,
    latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_met_ts ON metrics(ts);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, connect() as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def execute(sql: str, params: Sequence[Any] = ()) -> int:
    """Run a write statement; returns lastrowid."""
    with _write_lock, connect() as conn:
        cur = conn.execute(sql, params)
        conn.commit()
        return cur.lastrowid or 0


def executemany(sql: str, rows: Iterable[Sequence[Any]]) -> None:
    with _write_lock, connect() as conn:
        conn.executemany(sql, list(rows))
        conn.commit()


def query(sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    with connect() as conn:
        return conn.execute(sql, params).fetchall()


def query_one(sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
    rows = query(sql, params)
    return rows[0] if rows else None


def query_df(sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=list(params))


# --------------------------------------------------------------------------- #
# Settings (JSON values, defaults from config.DEFAULT_SETTINGS)
# --------------------------------------------------------------------------- #
def get_setting(key: str, default: Any = None) -> Any:
    row = query_one("SELECT value FROM settings WHERE key=?", (key,))
    if row is not None:
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            pass
    if default is not None:
        return default
    return config.DEFAULT_SETTINGS.get(key)


def set_setting(key: str, value: Any) -> None:
    execute(
        "INSERT INTO settings(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value)),
    )


def all_settings() -> dict[str, Any]:
    out = dict(config.DEFAULT_SETTINGS)
    for r in query("SELECT key,value FROM settings"):
        try:
            out[r["key"]] = json.loads(r["value"])
        except json.JSONDecodeError:
            continue
    return out


def get_routing() -> dict[str, str]:
    routing = dict(config.DEFAULT_ROUTING)
    saved = get_setting("routing", default={})
    if isinstance(saved, dict):
        routing.update(saved)
    return routing


def wipe_demo_data() -> int:
    """Delete rows flagged as demo (source='demo'), including their evidence files."""
    removed = 0
    with _write_lock, connect() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM incidents WHERE source='demo'")]
        paths = [r["path"] for r in conn.execute("SELECT path FROM evidence WHERE source='demo'")]
        for iid in ids:
            conn.execute("DELETE FROM incident_actions WHERE incident_id=?", (iid,))
            conn.execute("DELETE FROM dispatches WHERE incident_id=?", (iid,))
            conn.execute("DELETE FROM events WHERE incident_id=?", (iid,))
            conn.execute("DELETE FROM evidence_access_log WHERE evidence_id IN "
                         "(SELECT id FROM evidence WHERE incident_id=?)", (iid,))
            conn.execute("DELETE FROM evidence WHERE incident_id=?", (iid,))
            conn.execute("DELETE FROM incidents WHERE id=?", (iid,))
            removed += 1
        conn.execute("DELETE FROM review_queue WHERE reason LIKE '[DEMO]%'")
        conn.commit()
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass
    return removed
