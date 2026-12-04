"""Retention DSS for partial churners: Streamlit app.

Run locally:   streamlit run app.py
"""
import hmac

import streamlit as st

from dss import ui
from views import (assess, customers, dashboard, data_import, evidence, figures_page, interventions, simulate_page)

st.set_page_config(page_title="Retention DSS", page_icon=":material/monitoring:", layout="wide")


def password_ok() -> bool:
    """Optional sign-in: set APP_PASSWORD in Streamlit secrets to require it."""
    try:
        expected = st.secrets.get("APP_PASSWORD")
    except Exception:  # no secrets file
        expected = None
    if not expected or st.session_state.get("signed_in"):
        return True
    st.title("Retention DSS")
    st.caption("Partial-churn decision support. Sign in to continue.")
    with st.form("signin"):
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(pw, str(expected)):
                st.session_state.signed_in = True
                st.rerun()
            st.error("That password is not correct.")
    return False


if not password_ok():
    st.stop()

pages = {
    "dashboard": st.Page(dashboard.render, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
    "customers": st.Page(customers.render, title="Customers", icon=":material/group:", url_path="customers"),
    "figures": st.Page(figures_page.render, title="Results figures", icon=":material/bar_chart:", url_path="figures"),
    "simulate": st.Page(simulate_page.render, title="Simulate", icon=":material/casino:", url_path="simulate"),
    "data": st.Page(data_import.render, title="Data import", icon=":material/upload_file:", url_path="data-import"),
    "assess": st.Page(assess.render, title="Assess one customer", icon=":material/person_search:", url_path="assess"),
    "evidence": st.Page(evidence.render, title="Model evidence", icon=":material/science:", url_path="evidence"),
    "knowledge": st.Page(interventions.render, title="Interventions", icon=":material/rule:", url_path="interventions"),
}
ui.PAGES.update(pages)
nav = st.navigation({"Retention DSS": list(pages.values())[:4], "Data and model": list(pages.values())[4:]})

d = ui.ds()
with st.sidebar:
    st.markdown("**Active data**")
    st.write(d.label)
    if d.source == "sim":
        st.caption("Simulated customers, not real ones.")
    if d.source != "study" and st.button("Switch to study data", width="stretch"):
        ui.set_ds(ui.study())
        st.rerun()
    st.page_link(pages["data"], label="Upload data", icon=":material/upload:")
    st.divider()
    st.caption("Random Forest trained on 529 Tigo customers (Chapter Three). Scores rank customers for retention work; "
               "see Model evidence for accuracy.")

if d.source == "sim":
    c1, c2 = st.columns([4, 1])
    c1.warning("**Simulated data.** These are generated customers, not real ones. Results are for testing and what-if analysis only.")
    prev = st.session_state.get("prev_ds")
    if c2.button(f"Return to {'study data' if prev is None or prev.source == 'study' else prev.name}", width="stretch"):
        ui.leave_sim()
        st.rerun()

nav.run()
