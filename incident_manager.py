"""
Incident management: creation, lifecycle transitions, notes and action history.

Lifecycle (enforced): New -> Under Review -> Verified -> Assigned -> Resolved,
with False Positive reachable from any open state. Every change is appended to
`incident_actions` (who / what / when).
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import pandas as pd

import config
from src import database as db
from src.response_router import department_for

log = logging.getLogger("sentinel.incident")


class InvalidTransition(ValueError):
    pass


def _next_id() -> str:
    day = datetime.now().strftime("%Y%m%d")
    row = db.query_one("SELECT COUNT(*) AS n FROM incidents WHERE id LIKE ?", (f"INC-{day}-%",))
    n = (row["n"] if row else 0) + 1
    while db.query_one("SELECT 1 FROM incidents WHERE id=?", (f"INC-{day}-{n:04d}",)):
        n += 1
    return f"INC-{day}-{n:04d}"


def add_action(incident_id: str, actor: str, action: str, details: str = "") -> None:
    db.execute("INSERT INTO incident_actions(incident_id,ts,actor,action,details) VALUES(?,?,?,?,?)",
               (incident_id, db.now_iso(), actor, action, details))


def create_incident(category: str, camera_id: str, confidence: float, *,
                    detected_at: Optional[str] = None,
                    status: str = "New", verification_status: str = "Auto-Verified",
                    evidence_path: Optional[str] = None, source: str = "live",
                    notes: str = "", actor: str = "system",
                    verified_at: Optional[str] = None) -> str:
    if status not in config.INCIDENT_STATUSES:
        raise ValueError(f"Unknown status {status!r}")
    iid = _next_id()
    now = db.now_iso()
    severity = config.SAFETY_EVENTS.get(category, {}).get("severity", "Medium")
    dept = department_for(category)
    db.execute(
        "INSERT INTO incidents(id,category,camera_id,detected_at,verified_at,confidence,severity,status,"
        "verification_status,department,evidence_path,source,notes,created_at,updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (iid, category, camera_id, detected_at or now, verified_at or now, round(float(confidence), 4),
         severity, status, verification_status, dept, evidence_path, source, notes, now, now))
    add_action(iid, actor, "created",
               f"{verification_status}; confidence {confidence:.2f}; suggested department: {dept}")
    return iid


def get(incident_id: str):
    return db.query_one("SELECT * FROM incidents WHERE id=?", (incident_id,))


def actions(incident_id: str) -> pd.DataFrame:
    return db.query_df("SELECT ts, actor, action, details FROM incident_actions "
                       "WHERE incident_id=? ORDER BY id", (incident_id,))


def list_incidents(status: Optional[str] = None, category: Optional[str] = None,
                   camera_id: Optional[str] = None, source: Optional[str] = None,
                   limit: int = 1000) -> pd.DataFrame:
    sql, params = "SELECT * FROM incidents WHERE 1=1", []
    for col, val in (("status", status), ("category", category),
                     ("camera_id", camera_id), ("source", source)):
        if val and val != "All":
            sql += f" AND {col}=?"
            params.append(val)
    sql += " ORDER BY detected_at DESC LIMIT ?"
    params.append(limit)
    return db.query_df(sql, params)


def set_status(incident_id: str, new_status: str, actor: str = "operator", note: str = "") -> None:
    inc = get(incident_id)
    if inc is None:
        raise KeyError(f"Incident {incident_id} not found")
    cur = inc["status"]
    if new_status == cur:
        return
    if new_status not in config.STATUS_TRANSITIONS.get(cur, []):
        raise InvalidTransition(f"Cannot move {incident_id} from '{cur}' to '{new_status}'. "
                                f"Allowed: {config.STATUS_TRANSITIONS.get(cur) or 'none (terminal)'}")
    now = db.now_iso()
    sets, params = ["status=?", "updated_at=?"], [new_status, now]
    if new_status == "Verified":
        sets += ["verification_status=?", "verified_at=?"]
        params += ["Human-Verified", now]
    elif new_status == "False Positive":
        sets.append("verification_status=?")
        params.append("Rejected")
    elif new_status == "Resolved":
        sets.append("resolved_at=?")
        params.append(now)
    db.execute(f"UPDATE incidents SET {', '.join(sets)} WHERE id=?", (*params, incident_id))
    add_action(incident_id, actor, f"status: {cur} -> {new_status}", note)


def assign_department(incident_id: str, department: str, actor: str = "operator") -> None:
    if department not in config.DEPARTMENTS:
        raise ValueError(f"Unknown department {department!r}")
    db.execute("UPDATE incidents SET department=?, updated_at=? WHERE id=?",
               (department, db.now_iso(), incident_id))
    add_action(incident_id, actor, "department set", department)


def add_note(incident_id: str, text: str, actor: str = "operator") -> None:
    if not text.strip():
        raise ValueError("Note is empty")
    add_action(incident_id, actor, "note", text.strip())


def set_evidence_path(incident_id: str, path: str) -> None:
    db.execute("UPDATE incidents SET evidence_path=? WHERE id=?", (path, incident_id))


# --------------------------------------------------------------------------- #
# False-positive review queue
# --------------------------------------------------------------------------- #
def pending_reviews() -> pd.DataFrame:
    return db.query_df("SELECT * FROM review_queue WHERE status='Pending' ORDER BY id DESC")


def all_reviews(limit: int = 500) -> pd.DataFrame:
    return db.query_df("SELECT * FROM review_queue ORDER BY id DESC LIMIT ?", (limit,))


def confirm_review(review_id: int, operator: str) -> str:
    """Human confirms a queued detection -> becomes a Verified (Human-Verified) incident."""
    from src import evidence_manager as ev
    row = db.query_one("SELECT * FROM review_queue WHERE id=?", (review_id,))
    if row is None:
        raise KeyError(review_id)
    if row["status"] != "Pending":
        raise ValueError(f"Review item already {row['status']}")
    if not operator.strip():
        raise ValueError("Operator name is required")
    now = db.now_iso()
    demo = str(row["reason"] or "").startswith("[DEMO]")
    iid = create_incident(row["category"], row["camera_id"], row["avg_conf"] or 0.0,
                          detected_at=row["ts"], status="Verified", verification_status="Human-Verified",
                          evidence_path=row["evidence_path"], source="demo" if demo else "live",
                          notes=f"Confirmed from review queue. {row['reason'] or ''}", actor=operator,
                          verified_at=now)
    db.execute("UPDATE review_queue SET status='Confirmed', reviewed_by=?, reviewed_at=?, incident_id=? WHERE id=?",
               (operator, now, iid, review_id))
    if row["evidence_path"]:
        er = db.query_one("SELECT id FROM evidence WHERE path=?", (row["evidence_path"],))
        if er:
            ev.attach_to_incident(er["id"], iid)
    from src import response_router as router
    router.propose_dispatch(iid, actor=operator)
    add_action(iid, operator, "review confirmed", f"review item #{review_id}")
    return iid


def dismiss_review(review_id: int, operator: str) -> None:
    """Human marks a queued detection as a false positive (counted in FP statistics)."""
    row = db.query_one("SELECT status FROM review_queue WHERE id=?", (review_id,))
    if row is None:
        raise KeyError(review_id)
    if row["status"] != "Pending":
        raise ValueError(f"Review item already {row['status']}")
    db.execute("UPDATE review_queue SET status='Dismissed', reviewed_by=?, reviewed_at=? WHERE id=?",
               (operator, db.now_iso(), review_id))
