import altair as alt
import pandas as pd
import streamlit as st

from dss import exports, ui
from dss.core import FEATURES, NAME, auc


def render():
    d = ui.ds()
    df = d.df
    n = len(df)
    at_risk = df[df.pred == 1]
    hi = int(df.level.isin(["HIGH", "VERY HIGH"]).sum())
    why = pd.Series([f for _, r in at_risk.iterrows() for f in (r.top1, r.top2, r.top3) if isinstance(f, str)]).value_counts()

    st.title(f"{at_risk.shape[0] / n:.0%} of customers are at risk"
             + (f", most often over {NAME[why.index[0]].lower()}" if len(why) else ""))
    st.caption(f"{d.label}: scored by the Random Forest. {hi} are high or very high risk and should be contacted first.")

    k = [("Customers scored", f"{n:,}", None), ("Predicted at risk", f"{len(at_risk):,}", f"{ui.pct(len(at_risk) / n)} of customers; risk probability above 0.5"),
         ("High or very high risk", f"{hi:,}", "Risk probability above 0.6"), ("Average risk", ui.pct(df.p.mean()), None)]
    if d.has_obs:
        k += [("Observed at risk", ui.pct(df.obs.mean()), "From the behaviour score (below 3.5 = risk)"),
              ("Model agrees with observed", ui.pct((df.obs == df.pred).mean()), None)]
    ui.kpi_row(k)

    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Download full results (Excel)", lambda: exports.workbook(d), f"retention-results-{ui.file_stub(d)}.xlsx",
                       type="primary", width="stretch")
    c2.download_button("Download results (CSV)", lambda: exports.csv_bytes(exports.results_table(d, df.sort_values("p", ascending=False))),
                       f"retention-results-{ui.file_stub(d)}.csv", width="stretch")
    if d.source == "file" and d.quality.get("notes"):
        st.info("**Data notes.** " + " ".join(d.quality["notes"]))

    st.divider()
    a, b = st.columns(2)
    with a:
        st.subheader("How severe the risk is")
        st.caption("Customers by predicted risk level: low up to 40%, moderate up to 60%, high up to 80%, very high above 80%.")
        st.altair_chart(ui.level_bar(df), width="stretch")
        ui.level_legend(df)
        st.markdown("**Spread of risk probability**")
        st.altair_chart(ui.probability_hist(df), width="stretch")
    with b:
        st.subheader("Why customers are at risk")
        st.caption(f"Number of the {len(at_risk)} customers predicted at risk for whom each factor is one of their top three reasons (SHAP).")
        if len(why):
            w = pd.DataFrame({"Factor": [NAME[f] for f in why.index], "Customers": why.values})
            st.altair_chart(ui.hbar(w, "Customers", "Factor"), width="stretch")
        else:
            st.write("No customer is predicted at risk.")

    a, b = st.columns(2)
    with a:
        st.subheader("Where at-risk customers differ")
        st.caption("Share who agree with each statement, largest gaps first.")
        ch = ui.agreement_gap(df)
        st.altair_chart(ch, width="stretch") if ch is not None else st.write("Needs customers both at risk and not at risk.")
    with b:
        st.subheader("Risk by segment")
        opts = {"Tenure": "ten_c", "Gender": "gender"}
        if d.has_op:
            opts["Operator"] = "op"
        opts.update({c[5:].title(): c for c in df.columns if c.startswith("seg__")})
        seg = st.selectbox("Segment by", list(opts), key="dash_seg")
        col = opts[seg]
        g = df.assign(_g=df[col].fillna("(missing)").astype(str).str.capitalize()).groupby("_g").agg(Customers=("pred", "size"), Rate=("pred", "mean")).reset_index()
        g = g.sort_values("Rate", ascending=False).head(16).rename(columns={"_g": seg})
        g["Group"] = g[seg] + " (" + g.Customers.astype(str) + ")"
        bars = alt.Chart(g).mark_bar().encode(
            x=alt.X("Rate:Q", axis=alt.Axis(format="%"), title="Share predicted at risk", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Group:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.condition(alt.datum.Customers < 10, alt.value("#ffd2b0"), alt.value(ui.ORANGE)),
            tooltip=[seg, "Customers", alt.Tooltip("Rate:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [df.pred.mean()]})).mark_rule(color=ui.NAVY, strokeWidth=2).encode(x="x:Q")
        st.altair_chart((bars + rule).properties(height=max(120, 28 * len(g))), width="stretch")
        st.caption("The dark line is the overall rate. Faded bars are groups of fewer than 10 customers.")

    st.subheader("Action plan")
    st.caption("Customers predicted at risk, grouped by the action their top factors call for.")
    plan = exports.action_plan(d)
    if len(plan):
        st.dataframe(plan.drop(columns=["Factor", "Customer IDs"]), hide_index=True, width="stretch")
        c1, c2 = st.columns([2, 1])
        opts = [f for f in plan.Factor if f in FEATURES]
        pick = c1.selectbox("Open the customers for an action", opts, format_func=lambda f: f"{NAME[f]}: {plan.set_index('Factor').loc[f, 'Recommended action']}")
        c2.write("")
        if c2.button("View these customers", width="stretch"):
            st.session_state.flt_factor = pick
            st.session_state.flt_pred = "At risk"
            st.switch_page(ui.PAGES["customers"])
    else:
        st.write("No customer is predicted at risk.")

    st.subheader("Customers to contact first")
    top = df.sort_values("p", ascending=False).head(10)
    view = pd.DataFrame({"Customer": top.id, "Risk": top.p, "Level": top.level.str.capitalize(),
                         "Main reasons": [", ".join(NAME[f] for f in (r.top1, r.top2, r.top3) if isinstance(f, str)) or "None" for r in top.itertuples()]})
    ev = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="dash_top",
                      column_config={"Risk": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1)})
    if ev.selection.rows:
        ui.customer_detail(d, top.index[ev.selection.rows[0]])
    else:
        st.caption("Select a row for the full explanation.")

    if d.has_obs:
        st.subheader("Model check against observed behaviour")
        tp = int(((df.obs == 1) & (df.pred == 1)).sum()); fp = int(((df.obs == 0) & (df.pred == 1)).sum())
        fn = int(((df.obs == 1) & (df.pred == 0)).sum()); tn = int(((df.obs == 0) & (df.pred == 0)).sum())
        if d.source == "study":
            st.caption("Most of these customers trained the model, so this overstates real accuracy. See Model evidence for test-set figures.")
        elif d.source == "sim" and d.sim and d.sim["method"] != "realistic":
            st.caption("In this simulation the behaviour answers are drawn independently of the service answers, so agreement near 50% is expected.")
        a, b = st.columns([1, 1.4])
        a.dataframe(pd.DataFrame({"Predicted not at risk": [tn, fn], "Predicted at risk": [fp, tp]},
                                 index=["Observed non-risk", "Observed risk"]), width="stretch")
        with b:
            ui.kpi_row([("Accuracy", ui.pct((tp + tn) / n), None), ("Precision", ui.pct(tp / max(1, tp + fp)), "Flagged customers who are truly at risk"),
                        ("Recall", ui.pct(tp / max(1, tp + fn)), "At-risk customers the model finds"),
                        ("ROC-AUC", f"{auc(df.p, df.obs):.3f}" if auc(df.p, df.obs) is not None else "n/a", None)])
