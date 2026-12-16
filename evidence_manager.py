"""
Evidence management.

* Snapshots are stored under evidence/YYYY-MM-DD/ with camera + timestamp metadata
  burned into the image.
* A SHA-256 hash is recorded at save time so tampering can be detected later.
* Every view / export / integrity check is written to `evidence_access_log`.
* Paths are validated to stay inside EVIDENCE_DIR (no path traversal).

NOTE: this is local, integrity-checked storage with access logging. It does not
encrypt files at rest; for production use add disk encryption (e.g. BitLocker).
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from src import database as db

log = logging.getLogger("sentinel.evidence")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _inside_evidence_dir(path: Path) -> bool:
    try:
        path.resolve().relative_to(config.EVIDENCE_DIR.resolve())
        return True
    except ValueError:
        return False


def save_snapshot(frame: np.ndarray, camera_id: str, *, incident_id: Optional[str] = None,
                  box: Optional[tuple[float, float, float, float]] = None,
                  caption: str = "", source: str = "live",
                  ts: Optional[datetime] = None) -> tuple[int, str]:
    """Annotate + save a frame. Returns (evidence_id, path)."""
    ts = ts or datetime.now()
    img = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 70, 244), 2)   # BGR red-ish
    h = img.shape[0]
    band = f"{camera_id} | {ts.strftime('%Y-%m-%d %H:%M:%S')} | {caption}".strip(" |")
    if source == "demo":
        band += " | SYNTHETIC DEMO"
    cv2.rectangle(img, (0, h - 22), (img.shape[1], h), (20, 20, 20), -1)
    cv2.putText(img, band[:110], (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (235, 211, 34), 1, cv2.LINE_AA)

    folder = config.EVIDENCE_DIR / ts.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    name = _SAFE.sub("_", f"{camera_id}_{ts.strftime('%H%M%S_%f')}_{incident_id or 'pending'}.jpg")
    path = folder / name
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise IOError(f"Could not write evidence file {path}")
    eid = db.execute(
        "INSERT INTO evidence(incident_id,camera_id,path,sha256,size_bytes,ts,source) VALUES(?,?,?,?,?,?,?)",
        (incident_id, camera_id, str(path), _sha256(path), path.stat().st_size, ts.isoformat(timespec="seconds"), source))
    db.execute("INSERT INTO evidence_access_log(evidence_id,ts,actor,action) VALUES(?,?,?,?)",
               (eid, db.now_iso(), "system", "created"))
    return eid, str(path)


def attach_to_incident(evidence_id: int, incident_id: str) -> None:
    db.execute("UPDATE evidence SET incident_id=? WHERE id=?", (incident_id, evidence_id))


def list_evidence(incident_id: Optional[str] = None, camera_id: Optional[str] = None, limit: int = 500):
    sql, params = "SELECT * FROM evidence WHERE 1=1", []
    if incident_id:
        sql += " AND incident_id=?"
        params.append(incident_id)
    if camera_id:
        sql += " AND camera_id=?"
        params.append(camera_id)
    sql += " ORDER BY ts DESC LIMIT ?"
    params.append(limit)
    return db.query(sql, params)


def log_access(evidence_id: int, actor: str, action: str) -> None:
    db.execute("INSERT INTO evidence_access_log(evidence_id,ts,actor,action) VALUES(?,?,?,?)",
               (evidence_id, db.now_iso(), actor, action))


def read_bytes(evidence_id: int, actor: str = "operator", action: str = "viewed") -> Optional[bytes]:
    """Return the file bytes and log the access. None if the file is missing/outside the store."""
    row = db.query_one("SELECT path FROM evidence WHERE id=?", (evidence_id,))
    if row is None:
        return None
    p = Path(row["path"])
    if not _inside_evidence_dir(p) or not p.exists():
        return None
    log_access(evidence_id, actor, action)
    return p.read_bytes()


def verify_integrity(evidence_id: int, actor: str = "operator") -> tuple[bool, str]:
    row = db.query_one("SELECT path, sha256 FROM evidence WHERE id=?", (evidence_id,))
    if row is None:
        return False, "Evidence record not found"
    p = Path(row["path"])
    if not p.exists():
        log_access(evidence_id, actor, "integrity_check:missing")
        return False, "File is missing from disk"
    ok = _sha256(p) == row["sha256"]
    log_access(evidence_id, actor, f"integrity_check:{'ok' if ok else 'MISMATCH'}")
    return ok, "Hash matches the value recorded at capture" if ok else "HASH MISMATCH - file was modified"


def access_log(evidence_id: Optional[int] = None, limit: int = 200):
    if evidence_id:
        return db.query("SELECT * FROM evidence_access_log WHERE evidence_id=? ORDER BY id DESC LIMIT ?",
                        (evidence_id, limit))
    return db.query("SELECT * FROM evidence_access_log ORDER BY id DESC LIMIT ?", (limit,))


def purge_older_than(days: int) -> int:
    """Delete live evidence older than `days` (retention policy). Returns files removed."""
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.query("SELECT id, path FROM evidence WHERE ts < ? AND source='live'", (cutoff,))
    n = 0
    for r in rows:
        p = Path(r["path"])
        if _inside_evidence_dir(p):
            p.unlink(missing_ok=True)
        db.execute("DELETE FROM evidence WHERE id=?", (r["id"],))
        log_access(r["id"], "system", "purged_by_retention_policy")
        n += 1
    return n
