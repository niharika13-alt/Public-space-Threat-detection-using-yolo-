"""Page 6 - Evidence Gallery."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import database as db
from src import evidence_manager as ev


def render(svc: Services) -> None:
    theme.page_header("Evidence Gallery", "Incident snapshots · SHA-256 integrity · every access is logged")
    op = theme.operator()
    tab_g, tab_l = st.tabs(["Gallery", "Access log"])

    with tab_g:
        incs = [r["id"] for r in db.query("SELECT DISTINCT incident_id AS id FROM evidence "
                                          "WHERE incident_id IS NOT NULL ORDER BY id DESC")]
        c1, c2, c3 = st.columns([2, 2, 1])
        inc = c1.selectbox("Incident", ["All"] + incs)
        cam = c2.selectbox("Camera", ["All"] + [r["id"] for r in db.query("SELECT id FROM cameras")])
        per = c3.selectbox("Per page", [6, 12, 24], index=1)
        rows = ev.list_evidence(None if inc == "All" else inc, None if cam == "All" else cam)
        if "demo" not in theme.sources():
            rows = [r for r in rows if r["source"] != "demo"]
        if not rows:
            theme.empty_state("No evidence stored yet.")
        else:
            pages = max(1, -(-len(rows) // per))
            page = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
            chunk = rows[(page - 1) * per: page * per]
            cols = st.columns(3)
            for i, r in enumerate(chunk):
                with cols[i % 3], st.container(border=True):
                    data = ev.read_bytes(r["id"], op, "viewed (gallery)")
                    if data:
                        st.image(data, width="stretch")
                    else:
                        st.warning("File missing")
                    tag = " · SYNTHETIC" if r["source"] == "demo" else ""
                    st.caption(f"{r['camera_id']} · {r['ts'].replace('T', ' ')} · {r['incident_id'] or 'unlinked'}{tag}")
                    a, b = st.columns(2)
                    if data:
                        a.download_button("⬇ Download", data, file_name=r["path"].replace("\\", "/").split("/")[-1],
                                          mime="image/jpeg", key=f"dl_{r['id']}", width="stretch",
                                          on_click=ev.log_access, args=(r["id"], op, "downloaded"))
                    if b.button("Verify hash", key=f"vh_{r['id']}", width="stretch"):
                        ok, msg = ev.verify_integrity(r["id"], op)
                        (st.success if ok else st.error)(msg)

    with tab_l:
        log_rows = ev.access_log(limit=500)
        if not log_rows:
            theme.empty_state("No access recorded.")
        else:
            df = pd.DataFrame([dict(r) for r in log_rows])
            theme.table(df[["ts", "evidence_id", "actor", "action"]])
            st.download_button("⬇ Export access log (CSV)", df.to_csv(index=False).encode(), "evidence_access_log.csv")
        st.markdown("#### Retention policy")
        days = int(db.get_setting("evidence_retention_days"))
        st.caption(f"Live evidence older than {days} days can be purged (synthetic demo evidence is never purged here).")
        if st.button("Purge expired live evidence now"):
            st.success(f"Removed {ev.purge_older_than(days)} file(s)")
