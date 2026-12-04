import pandas as pd
import streamlit as st

from dss import exports, ui
from dss.core import ITEMS, LEVELS, NAME, auc
from dss.simulate import METHODS, agree_share, simulate, upload_format


def _stats(d):
    df = d.df
    return {"Predicted at risk": df.pred.mean(), "High or very high risk": df.level.isin(["HIGH", "VERY HIGH"]).mean(),
            "Average risk probability": df.p.mean(), "Observed at risk (behaviour score)": df.obs.mean(),
            "Model agrees with observed": (df.obs == df.pred).mean(), "ROC-AUC against observed status": auc(df.p, df.obs)}


def render():
    study = ui.study()
    st.title("Simulate customers")
    st.caption("Generate random customers, score them with the same model and see the results here. Use it to test or demonstrate "
               "the system, or for what-if questions such as \"what if complaint handling improved?\". Simulated data is kept "
               "separate from real data and is always labelled.")

    out, settings = st.columns([1.25, 1])
    with settings:
        with st.container(border=True):
            st.subheader("Settings")
            n = st.number_input("Number of customers", 10, 50000, 1000, step=100, key="sim_n")
            method = st.radio("How answers are generated", list(METHODS), format_func=lambda m: METHODS[m][0],
                              captions=[METHODS[m][1] for m in METHODS], key="sim_method")
            noise = st.slider("Variation: share of answers re-drawn", 0, 100, 30, 5, format="%d%%", key="sim_noise",
                              disabled=method != "realistic")
            missing = st.slider("Answers left blank, to test missing data", 0, 40, 0, 5, format="%d%%", key="sim_missing")
            seed = st.number_input("Random seed", 1, 10_000_000, 2026, key="sim_seed",
                                   help="The same seed and settings always give the same customers.")
            custom, male, new_share = None, .5, .3
            if method == "custom":
                st.markdown("**What-if proportions**: share who agree with each statement, starting at the study's values.")
                if st.button("Reset to study values"):
                    for f in ITEMS:
                        st.session_state.pop(f"sim_c_{f}", None)
                    st.session_state.pop("sim_male", None)
                    st.session_state.pop("sim_new", None)
                    st.rerun()
                custom = {}
                cc = st.columns(2)
                for i, f in enumerate(ITEMS):
                    custom[f] = cc[i % 2].slider(NAME[f], 0, 100, int(round(agree_share(study.df, f) * 100)), format="%d%%", key=f"sim_c_{f}")
                male = cc[0].slider("Male customers", 0, 100, int(round((study.df.gender == "MALE").mean() * 100)), format="%d%%", key="sim_male") / 100
                new_share = cc[1].slider("New customers (3 years or less)", 0, 100,
                                         int(round((study.df.ten_y.dropna() <= 3).mean() * 100)), format="%d%%", key="sim_new") / 100
            go = st.button("Generate and score", type="primary", width="stretch")

    if go or "sim_ds" not in st.session_state:
        with st.spinner("Generating customers…"):
            st.session_state.sim_ds = simulate(study, int(n), int(seed), method, noise / 100, missing / 100, custom, male, new_share)
    s = st.session_state.sim_ds
    df = s.df

    with out:
        with st.container(border=True):
            st.subheader("Results")
            st.caption(f"{s.name}, {METHODS[s.sim['method']][0].lower()}"
                       + (f", {round(s.sim['noise'] * 100)}% of answers re-drawn" if s.sim["method"] == "realistic" else "")
                       + (f", {round(s.sim['missing'] * 100)}% of answers left blank" if s.sim["missing"] else "")
                       + ". Simulated, not real customers.")
            ui.kpi_row([("Customers", f"{len(df):,}", None), ("Predicted at risk", ui.pct(df.pred.mean()), None),
                        ("High or very high", f"{int(df.level.isin(['HIGH', 'VERY HIGH']).sum()):,}", None),
                        ("Observed at risk", ui.pct(df.obs.mean()), None)], per_row=4)
            st.altair_chart(ui.level_bar(df), width="stretch")
            ui.level_legend(df)

            st.markdown("**Compared with the study sample**")
            a, b = _stats(study), _stats(s)
            rows = []
            for k in a:
                is_auc = k.startswith("ROC")
                fmt = (lambda v: f"{v:.3f}") if is_auc else ui.pct
                diff = (b[k] - a[k]) if a[k] is not None and b[k] is not None else None
                rows.append({"Measure": k, "Study": fmt(a[k]) if a[k] is not None else "n/a", "Simulated": fmt(b[k]) if b[k] is not None else "n/a",
                             "Difference": "" if diff is None else (f"{diff:+.3f}" if is_auc else f"{diff * 100:+.1f} pts")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("The study figures include customers the model was trained on, so its agreement there is higher than on new data."
                       + (" In this mode the behaviour answers are drawn independently of the service answers, so agreement near 50% is "
                          "expected: use the predicted figures, not the model check." if s.sim["method"] != "realistic" else ""))

            ar = df[df.pred == 1]
            why = pd.Series([f for r in ar.itertuples() for f in (r.top1, r.top2, r.top3) if isinstance(f, str)]).value_counts().head(6)
            if len(why):
                st.markdown("**Main reasons among simulated at-risk customers**")
                st.altair_chart(ui.hbar(pd.DataFrame({"Factor": [NAME[f] for f in why.index], "Customers": why.values}), "Customers", "Factor"),
                                width="stretch")
            with st.expander("Share who agree with each statement", expanded=s.sim["method"] == "custom"):
                st.dataframe(pd.DataFrame({"Statement": [NAME[f] for f in ITEMS],
                                           "Study": [ui.pct(agree_share(study.df, f), 0) for f in ITEMS],
                                           "Simulated": [ui.pct(agree_share(df, f), 0) for f in ITEMS]}), hide_index=True, width="stretch")

            active = ui.ds() is s
            if active:
                st.success("These customers are the active data.")
            elif st.button("Show in dashboard, register and figures", type="primary"):
                ui.set_ds(s)
                st.switch_page(ui.PAGES["dashboard"])
            c1, c2 = st.columns(2)
            c1.download_button("Download simulated data (CSV)", lambda: upload_format(s).to_csv(index=False).encode("utf-8-sig"),
                               f"simulated-customers-{len(df)}-seed{s.sim['seed']}.csv", width="stretch")
            c2.download_button("Download results (Excel)", lambda: exports.workbook(s),
                               f"simulated-results-{len(df)}-seed{s.sim['seed']}.xlsx", width="stretch")
            st.caption("The CSV uses the upload format, so it can be imported again in Data import.")
