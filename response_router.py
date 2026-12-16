"""
Response routing and SIMULATED dispatch.

Safety guarantees (by design):
  * Dispatch is SIMULATED. This module never contacts any external service,
    phone number, email address, or emergency agency.
  * A dispatch is only created as "Pending Approval".
  * Approval requires the incident to be human-Verified first, and records
    which operator approved it.
  * Real-world escalation is deliberately not implemented. If you ever add it,
    it must live behind `approve()` and keep the human-approval requirement.
"""
from __future__ import annotations

import  logging
from typing import Optional

import config
from src import database as db

log = logging.getLogger("sentinel.router")

SIMULATED_DISPATCH = True   # hard-wired; shown in the UI as a "SIMULATED" badge


def department_for(category: str) -> str:
    return db.get_routing().get(category, config.FALLBACK_DEPARTMENT)


def set_route(category: str, department: str) -> None:
    if department not in config.DEPARTMENTS:
        raise ValueError(f"Unknown department {department!r}")
    routing = db.get_setting("routing", default={}) or {}
    routing[category] = department
    db.set_setting("routing", routing)


def propose_dispatch(incident_id: str, actor: str = "system") -> int:
    """Create a 'Pending Approval' simulated dispatch for an incident (idempotent)."""
    from src import incident_manager as im   # local import avoids a cycle
    inc = im.get(incident_id)
    if inc is None:
        raise KeyError(incident_id)
    existing = db.query_one(
        "SELECT id FROM dispatches WHERE incident_id=? AND status='Pending Approval'", (incident_id,))
    if existing:
        return existing["id"]
    dept = inc["department"] or department_for(inc["category"])
    msg = (f"[SIMULATED] {inc['severity']} {inc['category']} at {inc['camera_id']} "
           f"(confidence {inc['confidence']:.0%}). Awaiting operator approval for {dept}.")
    did = db.execute("INSERT INTO dispatches(incident_id,department,ts,status,message) VALUES(?,?,?,?,?)",
                     (incident_id, dept, db.now_iso(), "Pending Approval", msg))
    im.add_action(incident_id, actor, "dispatch proposed", f"{dept} (simulated, pending approval)")
    return did


def approve(dispatch_id: int, operator: str) -> None:
    from src import incident_manager as im
    d = db.query_one("SELECT * FROM dispatches WHERE id=?", (dispatch_id,))
    if d is None:
        raise KeyError(dispatch_id)
    if d["status"] != "Pending Approval":
        raise ValueError(f"Dispatch already {d['status']}")
    inc = im.get(d["incident_id"])
    if inc["status"] != "Verified":
        raise ValueError("Incident must be human-Verified before a dispatch can be approved "
                         f"(current status: {inc['status']}).")
    if not operator.strip():
        raise ValueError("Operator name is required for approval")
    db.execute("UPDATE dispatches SET status=?, decided_by=?, decided_at=? WHERE id=?",
               ("Approved (Simulated)", operator, db.now_iso(), dispatch_id))
    im.assign_department(d["incident_id"], d["department"], actor=operator)
    im.set_status(d["incident_id"], "Assigned", actor=operator,
                  note=f"Simulated dispatch to {d['department']} approved")
    log.info("Simulated dispatch %s approved by %s (no external contact made)", dispatch_id, operator)


def reject(dispatch_id: int, operator: str, reason: str = "") -> None:
    from src import incident_manager as im
    d = db.query_one("SELECT * FROM dispatches WHERE id=?", (dispatch_id,))
    if d is None:
        raise KeyError(dispatch_id)
    if d["status"] != "Pending Approval":
        raise ValueError(f"Dispatch already {d['status']}")
    db.execute("UPDATE dispatches SET status=?, decided_by=?, decided_at=? WHERE id=?",
               ("Rejected", operator, db.now_iso(), dispatch_id))
    im.add_action(d["incident_id"], operator, "dispatch rejected", reason)


def dispatches(status: Optional[str] = None):
    if status:
        return db.query("SELECT d.*, i.category, i.camera_id, i.severity, i.confidence, i.status AS incident_status "
                        "FROM dispatches d JOIN incidents i ON i.id=d.incident_id "
                        "WHERE d.status=? ORDER BY d.id DESC", (status,))
    return db.query("SELECT d.*, i.category, i.camera_id, i.severity, i.confidence, i.status AS incident_status "
                    "FROM dispatches d JOIN incidents i ON i.id=d.incident_id ORDER BY d.id DESC")
