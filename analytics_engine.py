"""
Analytics and reporting.

Every number shown in the dashboard is computed from the SQLite database.
Rows created by the synthetic demo seeder or the simulated camera are tagged
source='demo'; callers choose which sources to include and the UI states
clearly when synthetic data is part of a view.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

import config
from src import database as db

log = logging.getLogger("sentinel.analytics")
ALL_SOURCES = ("live", "demo")


def _in(sources: Sequence[str]) -> tuple[str, list[str]]:
    srcs = list(sources) or ["__none__"]
    return ",".join("?" * len(srcs)), srcs


def demo_counts() -> dict[str, int]:
    r = db.query_one("SELECT COUNT(*) n FROM incidents WHERE source='demo'")
    return {"demo_incidents": r["n"] if r else 0}


def _incidents(start: Optional[str], end: Optional[str], sources: Sequence[str]) -> pd.DataFrame:
    ph, params = _in(sources)
    sql = f"SELECT * FROM incidents WHERE source IN ({ph})"
    if start:
        sql += " AND detected_at >= ?"
        params.append(start)
    if end:
        sql += " AND detected_at < ?"
        params.append(end)
    return db.query_df(sql + " ORDER BY detected_at DESC", params)


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def kpis(start: Optional[str] = None, end: Optional[str] = None,
         sources: Sequence[str] = ALL_SOURCES, active_cameras: int = 0, system_fps: float = 0.0) -> dict:
    inc = _incidents(start, end, sources)
    ph, params = _in(sources)

    # Events detected = every candidate that reached a verification decision
    evq = f"SELECT COUNT(*) n FROM events WHERE 1=1"
    ep: list = []
    if start:
        evq += " AND ts >= ?"
        ep.append(start)
    if end:
        evq += " AND ts < ?"
        ep.append(end)
    events_detected = db.query_one(evq, ep)["n"]
    # Demo-source filtering for events: join via incident when possible; otherwise count all
    if "demo" not in sources:
        events_detected = db.query_one(
            evq + " AND (incident_id IS NULL OR incident_id IN (SELECT id FROM incidents WHERE source='live'))", ep)["n"]

    confirmed = inc[inc["status"].isin(["Verified", "Assigned", "Resolved"])]
    fp_incidents = int((inc["status"] == "False Positive").sum()) if len(inc) else 0
    q = "SELECT COUNT(*) n FROM review_queue WHERE status='Dismissed'"
    qp: list = []
    if start:
        q += " AND ts >= ?"
        qp.append(start)
    if end:
        q += " AND ts < ?"
        qp.append(end)
    dismissed = db.query_one(q, qp)["n"]
    fp = fp_incidents + dismissed
    decided = fp + len(confirmed)
    fp_rate = (fp / decided) if decided else None            # None -> "n/a", never a fake 0%

    ver = inc[inc["verification_status"].isin(["Auto-Verified", "Human-Verified"])].copy()
    avg_ver = None
    if len(ver):
        d = (pd.to_datetime(ver["verified_at"]) - pd.to_datetime(ver["detected_at"])).dt.total_seconds()
        d = d[d >= 0]
        avg_ver = float(d.mean()) if len(d) else None

    total_cams = db.query_one("SELECT COUNT(*) n FROM cameras")["n"]
    return {
        "total_cameras": total_cams,
        "active_cameras": active_cameras,
        "events_detected": int(events_detected),
        # passed multi-frame verification (auto) or confirmed by a human, and not later rejected
        "verified_incidents": int((inc["verification_status"].isin(["Auto-Verified", "Human-Verified"])
                                   & (inc["status"] != "False Positive")).sum()) if len(inc) else 0,
        "total_incidents": int(len(inc)),
        "false_positive_rate": fp_rate,
        "false_positives": int(fp),
        "decided": int(decided),
        "avg_verification_s": avg_ver,
        "review_pending": db.query_one("SELECT COUNT(*) n FROM review_queue WHERE status='Pending'")["n"],
        "system_fps": system_fps,
    }


def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


# --------------------------------------------------------------------------- #
# Chart / table data
# --------------------------------------------------------------------------- #
def incident_distribution(start=None, end=None, sources=ALL_SOURCES) -> pd.DataFrame:
    inc = _incidents(start, end, sources)
    if inc.empty:
        return pd.DataFrame(columns=["category", "incidents"])
    return inc.groupby("category").size().reset_index(name="incidents").sort_values("incidents", ascending=False)


def camera_activity(start=None, end=None, sources=ALL_SOURCES) -> pd.DataFrame:
    inc = _incidents(start, end, sources)
    cams = pd.DataFrame([dict(r) for r in db.query("SELECT id, name FROM cameras")])
    if cams.empty:
        return pd.DataFrame(columns=["camera_id", "name", "incidents", "false_positives", "avg_confidence"])
    out = cams.rename(columns={"id": "camera_id"})
    if inc.empty:
        out["incidents"], out["false_positives"], out["avg_confidence"] = 0, 0, None
        return out
    g = inc.groupby("camera_id").agg(incidents=("id", "count"),
                                     false_positives=("status", lambda s: int((s == "False Positive").sum())),
                                     avg_confidence=("confidence", "mean")).reset_index()
    out = out.merge(g, on="camera_id", how="left")
    out[["incidents", "false_positives"]] = out[["incidents", "false_positives"]].fillna(0).astype(int)
    out["avg_confidence"] = out["avg_confidence"].round(3)
    return out


def incidents_by_day(days: int = 7, sources=ALL_SOURCES, end_date: Optional[date] = None) -> pd.DataFrame:
    end_date = end_date or date.today()
    start_date = end_date - timedelta(days=days - 1)
    inc = _incidents(start_date.isoformat(), (end_date + timedelta(days=1)).isoformat(), sources)
    idx = pd.date_range(start_date, end_date).date
    if inc.empty:
        return pd.DataFrame({"day": idx, "incidents": 0})
    inc["day"] = pd.to_datetime(inc["detected_at"]).dt.date
    s = inc.groupby("day").size().reindex(idx, fill_value=0)
    return pd.DataFrame({"day": s.index, "incidents": s.values})


def category_by_day(days: int = 7, sources=ALL_SOURCES, end_date: Optional[date] = None) -> pd.DataFrame:
    end_date = end_date or date.today()
    start_date = end_date - timedelta(days=days - 1)
    inc = _incidents(start_date.isoformat(), (end_date + timedelta(days=1)).isoformat(), sources)
    if inc.empty:
        return pd.DataFrame(columns=["day", "category", "incidents"])
    inc["day"] = pd.to_datetime(inc["detected_at"]).dt.date
    return inc.groupby(["day", "category"]).size().reset_index(name="incidents")


def recent_timeline(limit: int = 12, sources=ALL_SOURCES) -> pd.DataFrame:
    ph, params = _in(sources)
    return db.query_df(
        f"SELECT id, detected_at, category, camera_id, severity, status, confidence "
        f"FROM incidents WHERE source IN ({ph}) ORDER BY detected_at DESC LIMIT ?", params + [limit])


def detections_by_label(hours: int = 24) -> pd.DataFrame:
    since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    return db.query_df("SELECT label, COUNT(*) AS detections, ROUND(AVG(confidence),3) AS avg_confidence "
                       "FROM detections WHERE ts >= ? GROUP BY label ORDER BY detections DESC", [since])


def detections_over_time(hours: int = 6) -> pd.DataFrame:
    since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    df = db.query_df("SELECT ts, label, camera_id FROM detections WHERE ts >= ?", [since])
    if df.empty:
        return pd.DataFrame(columns=["minute", "label", "detections"])
    df["minute"] = pd.to_datetime(df["ts"]).dt.floor("min")
    return df.groupby(["minute", "label"]).size().reset_index(name="detections")


def event_outcomes(start=None, end=None) -> pd.DataFrame:
    sql, p = "SELECT outcome, COUNT(*) AS events FROM events WHERE 1=1", []
    if start:
        sql += " AND ts >= ?"
        p.append(start)
    if end:
        sql += " AND ts < ?"
        p.append(end)
    return db.query_df(sql + " GROUP BY outcome ORDER BY events DESC", p)


def fps_history(hours: int = 1) -> pd.DataFrame:
    since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    return db.query_df("SELECT ts, camera_id, fps, latency_ms FROM metrics WHERE ts >= ? ORDER BY ts", [since])


def false_positive_analysis(start=None, end=None, sources=ALL_SOURCES) -> pd.DataFrame:
    """Per category: confirmed vs false positives (incident FPs + dismissed review items)."""
    inc = _incidents(start, end, sources)
    rows: dict[str, dict] = {}
    for _, r in inc.iterrows():
        d = rows.setdefault(r["category"], {"confirmed": 0, "false_positive": 0})
        if r["status"] == "False Positive":
            d["false_positive"] += 1
        elif r["status"] in ("Verified", "Assigned", "Resolved"):
            d["confirmed"] += 1
    for r in db.query("SELECT category FROM review_queue WHERE status='Dismissed'"):
        rows.setdefault(r["category"], {"confirmed": 0, "false_positive": 0})["false_positive"] += 1
    out = pd.DataFrame([{"category": k, **v} for k, v in rows.items()],
                       columns=["category", "confirmed", "false_positive"])
    if out.empty:
        return out.assign(fp_rate=[])
    tot = out["confirmed"] + out["false_positive"]
    out["fp_rate"] = (out["false_positive"] / tot.where(tot > 0)).round(3)
    return out.sort_values("false_positive", ascending=False)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def period_bounds(kind: str, ref: Optional[date] = None) -> tuple[str, str, str]:
    ref = ref or date.today()
    if kind == "daily":
        s, e = ref, ref + timedelta(days=1)
        label = f"Daily report - {ref.isoformat()}"
    elif kind == "weekly":
        s, e = ref - timedelta(days=6), ref + timedelta(days=1)
        label = f"Weekly report - {s.isoformat()} to {ref.isoformat()}"
    else:
        raise ValueError("kind must be 'daily' or 'weekly'")
    return s.isoformat(), e.isoformat(), label


def export_csv(df: pd.DataFrame, name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    path = config.REPORTS_DIR / f"{safe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(path, index=False)
    return path


def build_pdf_report(kind: str, ref: Optional[date] = None, sources: Sequence[str] = ALL_SOURCES) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    start, end, title = period_bounds(kind, ref)
    k = kpis(start, end, sources)
    inc = _incidents(start, end, sources)
    dist = incident_distribution(start, end, sources)
    cams = camera_activity(start, end, sources)
    fpa = false_positive_analysis(start, end, sources)

    path = config.REPORTS_DIR / f"sentinel_{kind}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title=title, author=config.APP_NAME)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=colors.HexColor("#0E7490"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#0F172A"), fontSize=13, spaceBefore=10)
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, textColor=colors.HexColor("#475569"))

    def table(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    story = [Paragraph(f"{config.APP_NAME} - {title}", h1),
             Paragraph(f"{config.APP_TAGLINE}<br/>Generated {datetime.now():%Y-%m-%d %H:%M}", small)]
    n_demo = int((inc["source"] == "demo").sum()) if len(inc) else 0
    if n_demo:
        story += [Spacer(1, 4), Paragraph(
            f"<b>NOTE:</b> {n_demo} of {len(inc)} incidents in this period are SYNTHETIC DEMO / SIMULATED data.", small)]

    fp_txt = "n/a (no reviewed outcomes)" if k["false_positive_rate"] is None else f"{k['false_positive_rate']:.0%}"
    story += [Paragraph("Key metrics", h2), table([
        ["Metric", "Value"],
        ["Total incidents", k["total_incidents"]],
        ["Verified incidents", k["verified_incidents"]],
        ["Events detected (candidates)", k["events_detected"]],
        ["False-positive rate", fp_txt],
        ["Avg detection-to-verification time", fmt_duration(k["avg_verification_s"])],
        ["Pending review items", k["review_pending"]],
    ], [90 * mm, 60 * mm])]

    story.append(Paragraph("Event category distribution", h2))
    if dist.empty:
        story.append(Paragraph("No incidents in this period.", small))
    else:
        from reportlab.graphics.charts.barcharts import HorizontalBarChart
        from reportlab.graphics.shapes import Drawing
        d = Drawing(170 * mm, max(40, 18 * len(dist)) * 1.0)
        bc = HorizontalBarChart()
        bc.x, bc.y, bc.width, bc.height = 120, 8, 330, d.height - 16
        bc.data = [list(dist["incidents"][::-1])]
        bc.categoryAxis.categoryNames = list(dist["category"][::-1])
        bc.categoryAxis.labels.fontSize = 7
        bc.valueAxis.valueMin = 0
        bc.valueAxis.labels.fontSize = 7
        bc.bars[0].fillColor = colors.HexColor("#0E7490")
        d.add(bc)
        story.append(d)

    story.append(Paragraph("Camera activity", h2))
    story.append(table([["Camera", "Name", "Incidents", "False positives", "Avg confidence"]] +
                       [[r.camera_id, r["name"], r.incidents, r.false_positives,
                         "-" if pd.isna(r.avg_confidence) else f"{r.avg_confidence:.2f}"]
                        for _, r in cams.iterrows()]))

    story.append(Paragraph("False-positive analysis", h2))
    if fpa.empty:
        story.append(Paragraph("No reviewed outcomes in this period.", small))
    else:
        story.append(table([["Category", "Confirmed", "False positive", "FP rate"]] +
                           [[r.category, r.confirmed, r.false_positive,
                             "n/a" if pd.isna(r.fp_rate) else f"{r.fp_rate:.0%}"] for _, r in fpa.iterrows()]))

    story.append(Paragraph("Incident log (latest 40)", h2))
    if inc.empty:
        story.append(Paragraph("No incidents in this period.", small))
    else:
        rows = [["ID", "Detected", "Category", "Camera", "Conf.", "Status", "Dept."]]
        for _, r in inc.head(40).iterrows():
            rows.append([r["id"], r["detected_at"].replace("T", " "), r["category"], r["camera_id"],
                         f"{r['confidence']:.2f}", r["status"] + (" [demo]" if r["source"] == "demo" else ""),
                         r["department"] or "-"])
        story.append(table(rows, [28 * mm, 28 * mm, 38 * mm, 15 * mm, 12 * mm, 26 * mm, 33 * mm]))

    story += [Spacer(1, 8), Paragraph(
        "All dispatches in SENTINEL AI are simulated; no external agency is contacted automatically.", small)]
    doc.build(story)
    return path
