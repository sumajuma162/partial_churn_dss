import pandas as pd
import streamlit as st

from dss import exports, ui
from dss.core import FEATURES, LEVELS, NAME


def render():
    d = ui.ds()
    df = d.df
    st.title("Customer risk register")
    st.caption("Every customer in the active data, scored and explained. Select a row for the full explanation and actions.")

    for k, v in {"flt_id": "", "flt_pred": "All", "flt_level": "All", "flt_factor": "Any", "flt_ten": "All",
                 "flt_gen": "All", "flt_op": "All", "flt_obs": "All", "flt_sort": "Highest risk first"}.items():
        st.session_state.setdefault(k, v)
    c = st.columns(5)
    c[0].text_input("Customer ID contains", key="flt_id")
    c[1].selectbox("Prediction", ["All", "At risk", "Not at risk"], key="flt_pred")
    c[2].selectbox("Risk level", ["All"] + LEVELS, key="flt_level", format_func=lambda x: x.capitalize())
    c[3].selectbox("Top factor", ["Any"] + FEATURES, key="flt_factor", format_func=lambda f: NAME.get(f, f))
    c[4].selectbox("Sort", ["Highest risk first", "Lowest risk first", "Customer ID"], key="flt_sort")
    c = st.columns(5)
    c[0].selectbox("Tenure", ["All", "NEW", "MEDIUM", "OLD"], key="flt_ten", format_func=lambda x: x.capitalize())
    c[1].selectbox("Gender", ["All", "FEMALE", "MALE"], key="flt_gen", format_func=lambda x: x.capitalize())
    if d.has_op:
        if st.session_state.flt_op not in ["All"] + d.op_list:
            st.session_state.flt_op = "All"
        c[2].selectbox("Operator", ["All"] + d.op_list, key="flt_op")
    if d.has_obs:
        c[3].selectbox("Observed status", ["All", "Risk", "Non-risk"], key="flt_obs")
    c[4].write("")
    if c[4].button("Clear filters", width="stretch"):
        for k in [k for k in st.session_state if k.startswith("flt_")]:
            del st.session_state[k]
        st.rerun()

    s = st.session_state
    m = pd.Series(True, index=df.index)
    if s.flt_id.strip():
        m &= df.id.str.upper().str.contains(s.flt_id.strip().upper(), regex=False)
    if s.flt_pred != "All":
        m &= df.pred == (1 if s.flt_pred == "At risk" else 0)
    if s.flt_level != "All":
        m &= df.level == s.flt_level
    if s.flt_factor != "Any":
        m &= (df.top1 == s.flt_factor) | (df.top2 == s.flt_factor) | (df.top3 == s.flt_factor)
    if s.flt_ten != "All":
        m &= df.ten_c == s.flt_ten
    if s.flt_gen != "All":
        m &= df.gender == s.flt_gen
    if d.has_op and s.flt_op != "All":
        m &= df.op == s.flt_op
    if d.has_obs and s.flt_obs != "All":
        m &= df.obs == (1 if s.flt_obs == "Risk" else 0)
    f = df[m]
    if s.flt_sort == "Customer ID":
        num = pd.to_numeric(f.id, errors="coerce")
        f = f.loc[num.sort_values().index] if num.notna().all() else f.sort_values("id")
    else:
        f = f.sort_values("p", ascending=s.flt_sort == "Lowest risk first")

    a, b, c2 = st.columns([2, 1, 1])
    a.markdown(f"**{len(f):,}** of {len(df):,} customers")
    b.download_button("Download list (Excel)", lambda: _xlsx(d, f), f"customer-list-{ui.file_stub(d)}.xlsx", width="stretch", disabled=f.empty)
    c2.download_button("Download list (CSV)", lambda: exports.csv_bytes(exports.results_table(d, f)), f"customer-list-{ui.file_stub(d)}.csv",
                       width="stretch", disabled=f.empty)

    view = pd.DataFrame({"ID": f.id})
    if d.has_op:
        view["Operator"] = f.op
    view["Gender"] = f.gender.fillna("Missing").str.capitalize()
    view["Tenure"] = f.ten_c.str.capitalize()
    view["Risk"] = f.p
    view["Level"] = f.level.str.capitalize()
    if d.has_obs:
        view["Observed"] = f.obs.map({1: "Risk", 0: "Non-risk"})
    view["Top reasons"] = [", ".join(NAME[x] for x in (r.top1, r.top2, r.top3) if isinstance(x, str)) or "None" for r in f.itertuples()]
    view["Filled"] = f.filled
    ev = st.dataframe(view, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row", key="reg_table",
                      column_config={"Risk": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1),
                                     "Filled": st.column_config.NumberColumn("Filled", help="Answers missing in the data and filled in")})
    if ev.selection.rows:
        st.divider()
        ui.customer_detail(d, f.index[ev.selection.rows[0]])


def _xlsx(d, f):
    import io
    buf = io.BytesIO()
    exports.results_table(d, f).to_excel(buf, index=False, sheet_name="Customers")
    return buf.getvalue()
