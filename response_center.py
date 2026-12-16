"""Page 7 - Response Center (simulated dispatch with mandatory human approval)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import database as db
from src import incident_manager as im
from src import response_router as router


def render(svc: Services) -> None:
    theme.page_header("Response Center", "Route verified incidents to departments · human approval required")
    theme.sim_banner("DISPATCH IS SIMULATED. Approving a dispatch only updates this system's records - "
                     "no emergency service, phone, e-mail or external system is ever contacted.")
    op = theme.operator()
    tab_p, tab_h, tab_r = st.tabs(["Pending approvals", "Dispatch history", "Routing rules"])

    with tab_p:
        pending = router.dispatches("Pending Approval")
        if not pending:
            theme.empty_state("No dispatches awaiting approval.")
        for d in pending:
            with st.container(border=True):
                c1, c2 = st.columns([3, 1.4])
                c1.markdown(f"**{d['incident_id']}** · {d['category']} · {d['camera_id']} &nbsp; "
                            f"{theme.severity_badge(d['severity'])} {theme.status_badge(d['incident_status'])}",
                            unsafe_allow_html=True)
                c1.caption(f"→ {d['department']} · confidence {d['confidence']:.0%} · proposed {d['ts'].replace('T', ' ')}")
                c1.write(d["message"])
                ready = d["incident_status"] == "Verified"
                if not ready:
                    c1.warning(f"Incident is '{d['incident_status']}'. A human must mark it **Verified** in "
                               "Incident Management before dispatch can be approved.")
                    if d["incident_status"] in ("New", "Under Review") and c1.button(
                            "Verify incident now", key=f"vf_{d['id']}"):
                        im.set_status(d["incident_id"], "Verified", op, "Verified from Response Center")
                        st.rerun()
                if c2.button("✔ Approve (simulated)", key=f"ap_{d['id']}", type="primary", width="stretch", disabled=not ready):
                    try:
                        router.approve(int(d["id"]), op)
                        st.toast("Simulated dispatch approved")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                reason = c2.text_input("Reject reason", key=f"rr_{d['id']}", label_visibility="collapsed",
                                       placeholder="Reason (optional)")
                if c2.button("✖ Reject", key=f"rj_{d['id']}", width="stretch"):
                    router.reject(int(d["id"]), op, reason)
                    st.rerun()

    with tab_h:
        rows = router.dispatches()
        if not rows:
            theme.empty_state("No dispatches yet.")
        else:
            df = pd.DataFrame([dict(r) for r in rows])
            theme.table(df[["id", "incident_id", "category", "department", "status", "ts", "decided_by", "decided_at"]])

    with tab_r:
        st.caption("Which department receives each event category. Changes apply to new incidents immediately.")
        routing = db.get_routing()
        with st.form("routing_form"):
            new = {}
            for cat in config.SAFETY_EVENTS:
                cur = routing.get(cat, config.FALLBACK_DEPARTMENT)
                new[cat] = st.selectbox(cat, config.DEPARTMENTS, index=config.DEPARTMENTS.index(cur), key=f"rt_{cat}")
            if st.form_submit_button("Save routing", type="primary"):
                for cat, dep in new.items():
                    router.set_route(cat, dep)
                st.success("Routing saved")
        if st.button("Reset routing to defaults"):
            db.set_setting("routing", {})
            st.rerun()
