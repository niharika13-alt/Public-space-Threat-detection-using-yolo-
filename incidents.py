"""Page 5 - Incident Management (+ false-positive review queue)."""
from __future__ import annotations

import streamlit as st

import config
from dashboard import theme
from dashboard.context import Services
from src import evidence_manager as ev
from src import incident_manager as im
from src import response_router as router


def render(svc: Services) -> None:
    theme.page_header("Incident Management", "Triage, verify, assign and resolve incidents · every action is logged")
    tab_inc, tab_rev = st.tabs(["Incidents", "False-positive review queue"])
    with tab_inc:
        _incidents()
    with tab_rev:
        _review_queue()


def _incidents() -> None:
    op = theme.operator()
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        status = c1.selectbox("Status", ["All"] + config.INCIDENT_STATUSES)
        category = c2.selectbox("Category", ["All"] + list(config.SAFETY_EVENTS))
        cam = c3.text_input("Camera ID contains", "")
    srcs = theme.sources()
    df = im.list_incidents(status, category)
    df = df[df["source"].isin(srcs)]
    if cam.strip():
        df = df[df["camera_id"].str.contains(cam.strip(), case=False)]
    if df.empty:
        theme.empty_state("No incidents match the filters.")
        return

    view = df[["id", "detected_at", "category", "camera_id", "confidence", "severity", "status",
               "verification_status", "department", "source"]]
    ev_sel = st.dataframe(view, width="stretch", hide_index=True, on_select="rerun",
                          selection_mode="single-row", key="inc_table",
                          column_config={"confidence": st.column_config.ProgressColumn(
                              "confidence", min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇ Export filtered list (CSV)", view.to_csv(index=False).encode(),
                       "incidents.csv", "text/csv")
    rows = ev_sel.selection.rows
    if not rows:
        st.caption("Select a row to open the incident.")
        return
    inc = im.get(view.iloc[rows[0]]["id"])
    iid = inc["id"]

    with st.container(border=True):
        a, b = st.columns([1, 1])
        with a:
            st.markdown(f"### {iid} &nbsp; {theme.status_badge(inc['status'])} {theme.severity_badge(inc['severity'])}",
                        unsafe_allow_html=True)
            if inc["source"] == "demo":
                theme.sim_banner("SYNTHETIC demo incident")
            st.markdown(
                f"**Category:** {inc['category']}  \n**Camera:** {inc['camera_id']}  \n"
                f"**Detected:** {inc['detected_at'].replace('T', ' ')}  \n**Confidence:** {inc['confidence']:.2f}  \n"
                f"**Verification:** {inc['verification_status']}  \n**Department:** {inc['department'] or '-'}  \n"
                f"**Notes:** {inc['notes'] or '-'}")
            erow = ev.list_evidence(incident_id=iid, limit=1)
            if erow:
                data = ev.read_bytes(erow[0]["id"], op, "viewed (incident page)")
                if data:
                    st.image(data, caption="Evidence snapshot", width="stretch")
                else:
                    st.warning("Evidence file is missing from disk.")
            else:
                st.caption("No evidence snapshot stored.")
        with b:
            st.markdown("#### Actions")
            allowed = config.STATUS_TRANSITIONS.get(inc["status"], [])
            if allowed:
                cols = st.columns(len(allowed))
                for col, target in zip(cols, allowed):
                    if target == "Assigned":
                        if col.button("Propose dispatch", key=f"as_{iid}", width="stretch",
                                      help="Creates a simulated dispatch awaiting approval in Response Center"):
                            router.propose_dispatch(iid, op)
                            st.toast("Dispatch proposed → Response Center")
                            st.rerun()
                        continue
                    if col.button(f"→ {target}", key=f"st_{iid}_{target}", width="stretch"):
                        try:
                            im.set_status(iid, target, op)
                            st.rerun()
                        except im.InvalidTransition as exc:
                            st.error(str(exc))
            else:
                st.caption("Terminal state - no further transitions.")
            dept = st.selectbox("Response department", config.DEPARTMENTS,
                                index=config.DEPARTMENTS.index(inc["department"]) if inc["department"] in config.DEPARTMENTS else 0,
                                key=f"dp_{iid}")
            if st.button("Update department", key=f"ud_{iid}"):
                im.assign_department(iid, dept, op)
                st.rerun()
            note = st.text_area("Add note", key=f"nt_{iid}", height=80)
            if st.button("Save note", key=f"sn_{iid}"):
                try:
                    im.add_note(iid, note, op)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            st.markdown("#### Action history")
            theme.table(im.actions(iid))


def _review_queue() -> None:
    op = theme.operator()
    theme.info_banner("Mid-confidence events and high-false-positive categories (e.g. person-down, sharp object) "
                      "wait here for a human decision. Nothing is dispatched until a person confirms.")
    pend = im.pending_reviews()
    if pend.empty:
        theme.empty_state("Review queue is empty.")
    for _, r in pend.iterrows():
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.2, 2, 1])
            if r["evidence_path"]:
                er = ev.list_evidence()
                match = next((e for e in er if e["path"] == r["evidence_path"]), None)
                if match:
                    data = ev.read_bytes(match["id"], op, "viewed (review queue)")
                    if data:
                        c1.image(data, width="stretch")
            c2.markdown(f"**{r['category']}** · {r['camera_id']}  \n`{r['ts'].replace('T', ' ')}` · "
                        f"avg conf {r['avg_conf']:.2f} · {r['hits']} frames  \n{r['reason']}")
            if c3.button("✔ Confirm → incident", key=f"rc_{r['id']}", type="primary", width="stretch"):
                try:
                    iid = im.confirm_review(int(r["id"]), op)
                    st.toast(f"Created {iid}")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            if c3.button("✖ Dismiss (false positive)", key=f"rd_{r['id']}", width="stretch"):
                im.dismiss_review(int(r["id"]), op)
                st.rerun()
    with st.expander("Review history"):
        theme.table(im.all_reviews()[["id", "ts", "camera_id", "category", "avg_conf", "status", "reviewed_by", "reviewed_at"]])
