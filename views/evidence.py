import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dss import figures, ui
from dss.core import NAME, load_results


def render():
    R = load_results()
    st.title("Model evidence")
    st.caption("How the model was built and tested: the Chapter Three analysis of 529 Tigo customers with 14 predictors.")
    st.warning("**Read before relying on the scores.** The system uses the Random Forest, as in the study, though Gaussian Naive Bayes "
               "ranked first on test ROC-AUC. All ten models are only modestly better than chance (AUC 0.49 to 0.65). Use the scores to "
               "rank and prioritise customers for retention work, not as a verdict on any single customer.")

    st.subheader("Ten models compared")
    st.caption("80/20 stratified split, 5-fold cross-validation, ranked by test ROC-AUC. The highlighted row is the model this system uses.")
    m = R["models"][["Rank", "Model", "Accuracy", "Precision", "Recall", "F1", "Test_ROC_AUC", "CV_ROC_AUC_Mean", "Cohen_Kappa"]].rename(
        columns={"Test_ROC_AUC": "Test AUC", "CV_ROC_AUC_Mean": "CV AUC", "Cohen_Kappa": "Kappa"})
    st.dataframe(m.style.format(precision=3).apply(lambda r: ["background-color:#fff1e6" if r.Model == "Random Forest" else ""] * len(r), axis=1),
                 hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Random Forest on the test set")
        cm = np.array(R["roc"]["Random Forest"]["cm"])
        st.dataframe(pd.DataFrame(cm, index=["Actual non-risk", "Actual risk"], columns=["Predicted non-risk", "Predicted risk"]), width="stretch")
        rf = R["models"].set_index("Model").loc["Random Forest"]
        ui.kpi_row([("Accuracy", f"{rf.Accuracy:.3f}", None), ("Precision", f"{rf.Precision:.3f}", None), ("Recall", f"{rf.Recall:.3f}", None),
                    ("CV AUC", f"{R['cv'].ROC_AUC.mean():.3f}", "Mean of 5 folds")])
    with b:
        st.subheader("ROC curves")
        st.pyplot(figures.fig_roc(ui.study()), width="stretch")

    st.subheader("Which factors are linked to risk")
    st.caption("Chi-square with Cramér's V, and odds ratios from the multivariable logistic regression. An odds ratio below 1 means "
               "agreeing lowers the odds of being at risk.")
    o = R["odds"].set_index("Variable")
    chi = R["chi"].copy()
    t = pd.DataFrame({"Factor": [NAME.get(v, v) for v in chi.Variable], "Chi-square": chi.Chi_Square.round(2),
                      "p (chi-square)": chi.P_Value, "Significance": chi.Significance, "Cramér's V": chi.Cramers_V,
                      "Odds ratio": [o.loc[v, "Odds_Ratio"] for v in chi.Variable],
                      "95% CI": [f"{o.loc[v, 'CI_Lower_95']:.2f} to {o.loc[v, 'CI_Upper_95']:.2f}" for v in chi.Variable],
                      "p (regression)": [o.loc[v, "P_Value"] for v in chi.Variable]})
    st.dataframe(t.style.format({"p (chi-square)": "{:.3f}", "Cramér's V": "{:.3f}", "Odds ratio": "{:.3f}", "p (regression)": "{:.3f}"}),
                 hide_index=True, width="stretch")
    f = o.reset_index().assign(Factor=lambda x: x.Variable.map(NAME).fillna(x.Variable))
    f["Effect"] = np.where(f.CI_Upper_95 < 1, "Lowers risk", np.where(f.CI_Lower_95 > 1, "Raises risk", "Not significant"))
    y = alt.Y("Factor:N", sort=alt.EncodingSortField("Odds_Ratio"), title=None, axis=alt.Axis(labelLimit=240))
    x = alt.X("Odds_Ratio:Q", scale=alt.Scale(type="log", domain=[.3, 2.6]), title="Odds ratio, 95% interval (log scale)")
    forest = (alt.Chart(f).mark_rule(color="#555").encode(x=alt.X("CI_Lower_95:Q", scale=alt.Scale(type="log", domain=[.3, 2.6])), x2="CI_Upper_95:Q", y=y)
              + alt.Chart(f).mark_circle(size=90, opacity=1).encode(x=x, y=y, color=alt.Color("Effect:N", scale=alt.Scale(
                  domain=["Lowers risk", "Raises risk", "Not significant"], range=["#1f78b4", ui.ORANGE, "#9aa8b8"]), legend=alt.Legend(orient="top", title=None)),
                  tooltip=["Factor", alt.Tooltip("Odds_Ratio:Q", format=".3f"), "P_Value"])
              + alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q"))
    st.altair_chart(forest.properties(height=26 * len(f)), width="stretch")
    fit = R["fit"]
    ui.kpi_row([(r.Statistic.replace("_", " "), f"{r.Value:.3f}" if "R2" in r.Statistic else f"{r.Value:.1f}", None) for r in fit.itertuples()])

    a, b = st.columns(2)
    with a:
        st.subheader("Importance by three methods")
        imp = R["imp"].sort_values("SHAP_Importance", ascending=False)
        st.dataframe(pd.DataFrame({"Factor": imp.Feature.map(NAME), "Impurity": imp.RF_Impurity, "Permutation": imp.Permutation_Importance,
                                   "SHAP": imp.SHAP_Importance}).style.format(precision=3), hide_index=True, width="stretch")
    with b:
        st.subheader("Association rules")
        st.caption("Apriori on favourable answers, minimum support 0.35.")
        r = R["rules"]
        st.dataframe(pd.DataFrame({"If agrees": r.Antecedent.map(lambda v: NAME.get(v, v)), "also agrees": r.Consequent.map(lambda v: NAME.get(v, v)),
                                   "Support": r.support, "Confidence": r.confidence, "Lift": r.lift}).style.format(precision=3),
                     hide_index=True, width="stretch")
        st.subheader("Multicollinearity (VIF)")
        st.caption("All below 5, so no predictor is redundant.")
        v = R["vif"]
        st.dataframe(pd.DataFrame({"Factor": v.Feature.map(NAME), "VIF": v.VIF.round(2)}), hide_index=True, width="stretch")
