import pandas as pd
import streamlit as st

from dss import ui
from dss.core import FEATURES, KB_DEFAULT, NAME, kb


def render():
    d = ui.ds()
    st.title("Intervention knowledge base")
    st.caption("The rules that turn a customer's top risk factors into actions. Edit an action to fit your retention policy; changes apply "
               "everywhere in this session. To make them permanent for everyone, change KB_DEFAULT in dss/core.py.")
    K = kb()
    at_risk = d.df[d.df.pred == 1]
    count = lambda f: int(((at_risk.top1 == f) | (at_risk.top2 == f) | (at_risk.top3 == f)).sum())
    table = pd.DataFrame({"Code": FEATURES, "Factor": [NAME[f] for f in FEATURES], "Issue it signals": [K[f][0] for f in FEATURES],
                          "Recommended action": [K[f][1] for f in FEATURES], "At-risk customers": [count(f) for f in FEATURES]})
    edited = st.data_editor(table, hide_index=True, width="stretch", disabled=["Code", "Factor", "Issue it signals", "At-risk customers"],
                            column_config={"Recommended action": st.column_config.TextColumn(width="large", required=True),
                                           "At-risk customers": st.column_config.NumberColumn(help="Customers in the active data predicted at risk with this factor among their top three reasons")},
                            key="kb_editor")
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Save changes", type="primary", width="stretch"):
        st.session_state.kb_edits = {r["Code"]: str(r["Recommended action"]).strip() for r in edited.to_dict("records")
                                     if str(r["Recommended action"] or "").strip() and str(r["Recommended action"]).strip() != KB_DEFAULT[r["Code"]][1]}
        st.success("Saved. Recommendations now use these actions.")
    if c2.button("Restore study defaults", width="stretch"):
        st.session_state.pop("kb_edits", None)
        st.session_state.pop("kb_editor", None)
        st.rerun()
    st.download_button("Download knowledge base (CSV)", edited.to_csv(index=False).encode("utf-8-sig"), "intervention-knowledge-base.csv")
