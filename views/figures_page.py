import streamlit as st

from dss import figures, ui
from dss.core import load_results


def _captions(d, choice) -> dict:
    src = f"{'Study sample' if d.source == 'study' else d.name}, n = {len(d.df)}"
    shap_src = (f"Study test set, n = {int((d.df.split == 'test').sum())} (as in the thesis)" if d.source == "study"
                else f"{d.name}, n = {len(d.df)}" + (" (2,500 shown)" if len(d.df) > 2500 else ""))
    live = figures.live_obs(d)
    _, kind = figures.permutation(d) if live else (None, "study")
    return {
        "01_risk_class_distribution": f"{src}. " + ("Observed classes from the behaviour score (below 3.5 = risk); predicted classes from the Random Forest at a 0.5 threshold."
                                                    if d.has_obs else "Predicted classes from the Random Forest at a 0.5 threshold; the data has no behaviour items for observed classes."),
        "02_tenure_distribution": f"{src}. Tenure in years, {int(d.df.ten_y.notna().sum())} customers with a valid value.",
        "03_model_roc_comparison": "Ten candidate models on the study's test set (106 customers)."
                                   + (f" The dotted black curve is the Random Forest on {d.name} against its observed status." if live else "")
                                   + " AdaBoost was retrained with a newer scikit-learn; its curve's AUC differs from the thesis by 0.001.",
        "04_confusion_matrix": (f"Random Forest predictions against observed status, {src}." if choice == "__live"
                                else "Test set of the study, 106 customers. The thesis figure shows Gaussian Naive Bayes."),
        "05_random_forest_feature_importance": "Mean decrease in impurity of the trained Random Forest. A property of the model, so the same for any data.",
        "06_permutation_feature_importance": ("Study test set, 30 repeats; bars show the mean and lines one standard deviation." if kind == "study" and d.source == "study"
                                              else f"{src}, against observed status, 10 repeats; bars show the mean and lines one standard deviation." if kind == "live"
                                              else "Study test set, 30 repeats. Recalculating it for this data needs the seven behaviour items."),
        "07_shap_summary_plot": f"{shap_src}. Each dot is a customer; red means the answer is coded 1 (agree, male or new customer), blue means 0. Dots right of zero push toward risk.",
        "08_shap_global_bar_plot": f"{shap_src}.",
        "09_risk_probability_distribution": f"{src}. The dashed line marks the 0.5 at-risk threshold.",
    }


@st.cache_data(show_spinner=False, max_entries=64)
def _png(fname: str, data_id: str, var: bool, choice: str, _d) -> bytes:
    fn = dict((f, fn) for f, _, fn in figures.FIGURES)[fname]
    fig = fn(_d, var, choice) if fn is figures.fig_cm else fn(_d, var)
    return figures.png(fig)


def render():
    d = ui.ds()
    st.title("Results figures")
    st.caption("The nine result figures from the analysis, drawn from the active data. Each downloads as a 300-dpi PNG with the thesis file name.")
    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    labels = c1.radio("Axis labels", ["Plain names", "Variable names (as in the thesis)"], horizontal=False, key="fig_labels")
    var = labels.startswith("Variable")
    models = list(load_results()["roc"])
    opts = models + (["__live"] if figures.live_obs(d) else [])
    choice = c2.selectbox("Model for the confusion matrix", opts, index=opts.index("Random Forest"), key="fig_cm",
                          format_func=lambda m: f"Random Forest on {d.name}" if m == "__live" else f"{m} (test set)")
    caps = _captions(d, choice)
    suffix = "" if d.source == "study" else "_" + ui.file_stub(d)
    data_id = d.uid
    c3.write("")
    c3.download_button("Download all figures (ZIP)", lambda: figures.zip_all(d, var, choice, caps, suffix),
                       f"results-figures-{ui.file_stub(d)}.zip", type="primary", width="stretch")
    st.caption(f"Active data: {d.label}.")

    cols = st.columns(2)
    for i, (fname, title, _) in enumerate(figures.FIGURES):
        with cols[i % 2]:
            with st.container(border=True):
                t = f"Confusion matrix — {'Random Forest on ' + d.name if choice == '__live' else choice}" if fname.startswith("04") else title
                st.markdown(f"**Figure {i + 1}. {t}**")
                st.caption(caps[fname])
                with st.spinner("Drawing…"):
                    img = _png(fname, data_id, var, choice, d)
                st.image(img, width="stretch")
                st.download_button("Download PNG", img, f"{fname}{suffix}.png", "image/png", key=f"dl_{fname}")
