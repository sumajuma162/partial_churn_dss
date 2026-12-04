from datetime import datetime

import pandas as pd
import streamlit as st

from dss import ui
from dss.core import (ITEMS, NAME, REFERENCE_YEAR, STATEMENT, behaviour_score, load_model, score, tenure_class, top_list)

OPTIONS = ["Strongly agree", "Agree", "Neutral", "Disagree", "Strongly disagree"]
TO_CODE = {"Strongly agree": "A", "Agree": "A", "Neutral": "F", "Disagree": "D", "Strongly disagree": "D"}
FROM_CODE = {"A": "Agree", "F": "Neutral", "D": "Disagree"}


def _load(gender, year, answers):
    st.session_state.as_gender = gender
    st.session_state.as_year = int(year)
    for f in ITEMS:
        st.session_state[f"as_{f}"] = answers.get(f, "Neutral")


def render():
    d = ui.ds()
    st.title("Assess one customer")
    st.caption("Enter one customer's answers. The risk, its explanation and the recommended actions update as you answer.")
    if "as_gender" not in st.session_state:
        top = d.df.sort_values("p", ascending=False).iloc[0]
        _load((top.gender or "FEMALE").capitalize(), REFERENCE_YEAR - top.ten_y if pd.notna(top.ten_y) else 2015,
              {f: FROM_CODE.get(top[f], "Neutral") for f in ITEMS})

    c = st.columns([1, 1, 1, 1.4])
    if c[0].button("Highest-risk customer", width="stretch"):
        top = d.df.sort_values("p", ascending=False).iloc[0]
        _load((top.gender or "FEMALE").capitalize(), REFERENCE_YEAR - top.ten_y if pd.notna(top.ten_y) else 2015,
              {f: FROM_CODE.get(top[f], "Neutral") for f in ITEMS})
        st.rerun()
    if c[1].button("Satisfied customer", width="stretch"):
        _load("Female", 2018, {f: "Agree" for f in ITEMS})
        st.rerun()
    if c[2].button("All neutral", width="stretch"):
        _load("Female", 2021, {})
        st.rerun()
    with c[3]:
        cid = st.selectbox("Load a customer from the active data", [""] + d.df.id.tolist()[:5000], key="as_load",
                           format_func=lambda x: x or "Choose an ID")
        if cid and st.session_state.get("as_loaded") != cid:
            r = d.df[d.df.id == cid].iloc[0]
            _load((r.gender or "FEMALE").capitalize(), REFERENCE_YEAR - r.ten_y if pd.notna(r.ten_y) else 2015,
                  {f: FROM_CODE.get(r[f], "Neutral") for f in ITEMS})
            st.session_state.as_loaded = cid
            st.rerun()

    form, result = st.columns([1.15, 1])
    with form:
        with st.container(border=True):
            st.markdown("**Customer profile**")
            a, b = st.columns(2)
            gender = a.radio("Gender", ["Female", "Male"], horizontal=True, key="as_gender")
            year = b.number_input("Year registered on the network", 1980, 2100, key="as_year")
            t = REFERENCE_YEAR - year
            tc = tenure_class(t)
            b.caption(f"{t} years by {REFERENCE_YEAR}, {tc.lower()}" if t >= 0 else f"After {REFERENCE_YEAR}, treated as over 6 years")
            st.markdown("**Service experience**")
            answers = {}
            for f in ITEMS:
                answers[f] = st.radio(f"{STATEMENT[f]} ({NAME[f]})", OPTIONS, horizontal=True, key=f"as_{f}")
            st.caption("Statements are short paraphrases of the questionnaire items. Strongly agree and strongly disagree count as agree "
                       "and disagree, as in the analysis.")

    row = {"id": "assessment", "op": "TIGO", "gender": gender.upper(), "ten_y": float(t) if t >= 0 else None, "ten_c": tc}
    row.update({f: TO_CODE[answers[f]] for f in ITEMS})
    one, S = score(pd.DataFrame([row]))
    r = one.iloc[0]
    with result:
        with st.container(border=True):
            m1, m2 = st.columns(2)
            m1.metric("Chance of partial churn", ui.pct(r.p))
            m2.metric("Risk level", r.level.capitalize())
            st.markdown(f"**{'Predicted at risk' if r.pred else 'Predicted not at risk'}**")
            st.markdown("**Recommended actions**")
            ui.actions_block(top_list(r))
            st.markdown(f"**How each answer moved the risk.** Average risk {load_model()['base']:.3f} plus these contributions gives {r.p:.3f}.")
            st.altair_chart(ui.contributions(S[0]), width="stretch")
        with st.container(border=True):
            st.markdown("**Save this assessment**")
            name = st.text_input("Customer name or number", key="as_name")
            if st.button("Save", type="primary"):
                st.session_state.setdefault("as_log", []).insert(0, {"Customer": name or "Unnamed customer", "Risk": round(float(r.p), 4),
                                                                     "Level": r.level.capitalize(), "Saved": datetime.now().strftime("%d %b %Y %H:%M")})
            log = st.session_state.get("as_log", [])
            if log:
                st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch",
                             column_config={"Risk": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1)})
                st.download_button("Download saved assessments (CSV)", pd.DataFrame(log).to_csv(index=False).encode("utf-8-sig"),
                                   "saved-assessments.csv")
            else:
                st.caption("Saved assessments appear here for this session.")

    st.divider()
    st.subheader("Observed partial-churn status")
    st.caption("The study's labelling rule: six behaviour answers scored 0, 0.5 or 1. A total below 3.5 means the customer already behaves "
               "like a partial churner.")
    a, b = st.columns(2)
    with a:
        x, y = st.columns(2)
        pf = x.number_input("Past usage frequency", 0, 10000, 9, key="as_pf")
        ff = y.number_input("Expected future frequency", 0, 10000, 6, key="as_ff")
        beh = {"PAST_FREQUENCY": pf, "FUTURE_FREQUENCY": ff}
        defaults = {"REDUCE_TRANSACTIONS": 1, "FUTURE_TRANSACTIONS": 2, "LOYAL": 1, "FIRST_CHOICE": 3, "SHARE_NEGATIVE_EXPERIENCE": 1}
        for f, i in defaults.items():
            beh[f] = TO_CODE[st.radio(STATEMENT[f], OPTIONS, index=i, horizontal=True, key=f"as_b_{f}")]
    total = float(behaviour_score(pd.DataFrame([beh])).iloc[0])
    with b:
        st.metric("Behaviour score", f"{total:g} of 6")
        if total < 3.5:
            st.error("Observed partial churner (RISK)")
        else:
            st.success("Not a partial churner (NON RISK)")
        st.caption("Threshold 3.5. This is the study's label; the model above predicts it from service experience alone.")
