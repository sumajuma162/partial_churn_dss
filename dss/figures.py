"""The nine result figures of the thesis, drawn from the active data with matplotlib."""
from __future__ import annotations

import io
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .core import FEATURES, NAME, Dataset, auc, encode, load_model, load_results, roc  # noqa: E402

BLUE, ORANGE, HIGH, LOW = "#3b78b8", "#dd8452", "#ff0052", "#008bfb"
PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.color": "#d9d9d9", "axes.edgecolor": "#cccccc",
                     "axes.linewidth": 1.2, "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 300,
                     "axes.titlesize": 13, "figure.facecolor": "white"})


def lab(f: str, var: bool) -> str:
    return f if var else NAME[f]


def shap_rows(ds: Dataset):
    """The thesis used the test set for SHAP and permutation; other data uses every row."""
    if ds.source == "study":
        idx = ds.df.index[ds.df["split"] == "test"].to_numpy()
    else:
        idx = ds.df.index.to_numpy()
    return idx


def live_obs(ds: Dataset) -> bool:
    return ds.source != "study" and ds.has_obs and ds.df["obs"].nunique() == 2


def fig_class(ds: Dataset, var=False):
    df = ds.df
    fig, ax = plt.subplots(figsize=(8, 5.6))
    classes = ["RISK", "NON RISK"]
    series = []
    if ds.has_obs:
        series.append(("Observed (behaviour score)", [int((df.obs == 1).sum()), int((df.obs == 0).sum())], BLUE))
    series.append(("Predicted by the model", [int(df.pred.sum()), int((df.pred == 0).sum())], ORANGE if ds.has_obs else BLUE))
    w = .8 / len(series)
    for j, (name, vals, col) in enumerate(series):
        x = np.arange(2) + (j - (len(series) - 1) / 2) * w
        bars = ax.bar(x, vals, w * .95, color=col, label=name)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(range(2), classes)
    ax.set_xlabel("Customer risk class")
    ax.set_ylabel("Number of customers")
    ax.set_ylim(0, max(max(s[1]) for s in series) * 1.15)
    ax.grid(axis="x", visible=False)
    if len(series) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    ax.set_title("Distribution of Partial-Churn Risk Classes")
    fig.tight_layout()
    return fig


def fig_tenure(ds: Dataset, var=False):
    t = ds.df["ten_y"].dropna().astype(float)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    if len(t) >= 5:
        ax.hist(t, bins=10, color=BLUE, edgecolor="white")
        ax.set_xlabel("Tenure (years)")
    else:
        c = ds.df["ten_c"].value_counts().reindex(["NEW", "MEDIUM", "OLD"]).fillna(0)
        bars = ax.bar([x.capitalize() for x in c.index], c.values, color=BLUE)
        ax.bar_label(bars, padding=3)
        ax.set_xlabel("Tenure class")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Customer Tenure")
    fig.tight_layout()
    return fig


def fig_roc(ds: Dataset, var=False):
    R = load_results()
    table = R["models"].set_index("Model")["Test_ROC_AUC"]
    fig, ax = plt.subplots(figsize=(10, 7.2))
    for i, (name, c) in enumerate(R["roc"].items()):
        a = table.get(name, c["auc"])
        ax.plot(c["fpr"], c["tpr"], color=PALETTE[i % 10], lw=3 if name == "Random Forest" else 1.6,
                label=f"{name} (AUC = {a:.3f})")
    if live_obs(ds):
        f, t = roc(ds.df.p, ds.df.obs)
        ax.plot(f, t, color="black", lw=2.6, ls=":", label=f"Random Forest on {ds.name} (AUC = {auc(ds.df.p, ds.df.obs):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE[0], label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-.03, 1.03)
    ax.set_ylim(-.03, 1.05)
    ax.legend(loc="lower right", fontsize=9, framealpha=.95)
    ax.set_title("ROC Curve Comparison of Candidate Models")
    fig.tight_layout()
    return fig


def confusion(ds: Dataset, choice: str):
    if choice == "__live" and ds.has_obs:
        m = np.zeros((2, 2), int)
        for o, p in zip(ds.df.obs, ds.df.pred):
            m[int(o), int(p)] += 1
        return m, f"Random Forest on {ds.name}"
    R = load_results()["roc"]
    choice = choice if choice in R else "Random Forest"
    return np.array(R[choice]["cm"]), choice


def fig_cm(ds: Dataset, var=False, choice="Random Forest"):
    m, name = confusion(ds, choice)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    cmap = LinearSegmentedColormap.from_list("b", ["#e2eef9", "#10305c"])
    im = ax.imshow(m, cmap=cmap)
    lo, hi = m.min(), m.max()
    for i in range(2):
        for j in range(2):
            t = (m[i, j] - lo) / (hi - lo) if hi > lo else 1
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=20, color="white" if t > .42 else "#10223a")
    ax.set_xticks([0, 1], ["NON RISK", "RISK"])
    ax.set_yticks([0, 1], ["NON RISK", "RISK"], rotation=90, va="center")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    return fig


def _hbars(items, xlabel, title, color=BLUE, err=False):
    items = items[::-1]
    fig, ax = plt.subplots(figsize=(10, 7.6))
    y = np.arange(len(items))
    vals = [i[1] for i in items]
    ax.barh(y, vals, color=color, xerr=[i[2] for i in items] if err else None, ecolor="#222222", capsize=0,
            error_kw={"lw": 1.8})
    ax.set_yticks(y, [i[0] for i in items])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if min(vals) < 0:
        ax.axvline(0, color="#888888", lw=1)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_rf_importance(ds: Dataset, var=False):
    imp = load_results()["imp"].sort_values("RF_Impurity", ascending=False)
    return _hbars([(lab(r.Feature, var), r.RF_Impurity) for r in imp.itertuples()], "Mean Decrease in Impurity",
                  "Random Forest Feature Importance")


def permutation(ds: Dataset, repeats: int = 10, seed: int = 42):
    """Permutation importance against observed status (study: the thesis' own test-set values)."""
    if ds.source == "study" or not live_obs(ds):
        p = load_results()["perm"]
        return [(r.Feature, r.Importance_Mean, r.Importance_SD) for r in p.itertuples()], "study"
    cached = getattr(ds, "_perm", None)
    if cached is not None:
        return cached, "live"
    M = load_model()
    X, _ = encode(ds.df)
    y = ds.df.obs.to_numpy()
    w = 1 << np.arange(len(FEATURES))
    base = auc(M["prob"][(X * w).sum(1)], y)
    rng = np.random.default_rng(seed)
    out = []
    for i, f in enumerate(FEATURES):
        vals = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, i] = rng.permutation(Xp[:, i])
            vals.append(base - auc(M["prob"][(Xp * w).sum(1)], y))
        out.append((f, float(np.mean(vals)), float(np.std(vals))))
    ds._perm = out
    return out, "live"


def fig_permutation(ds: Dataset, var=False):
    items, _ = permutation(ds)
    items = sorted(items, key=lambda r: -r[1])
    return _hbars([(lab(f, var), m, s) for f, m, s in items], "Decrease in ROC-AUC after permutation",
                  "Permutation Feature Importance — Random Forest", err=True)


def shap_importance(ds: Dataset):
    S = ds.shap[shap_rows(ds)]
    v = np.abs(S).mean(0)
    order = np.argsort(-v)
    return [(FEATURES[i], float(v[i])) for i in order]


def fig_shap_bar(ds: Dataset, var=False):
    return _hbars([(lab(f, var), v) for f, v in shap_importance(ds)], "mean(|SHAP value|) (average impact on model output)",
                  "Mean Absolute SHAP Importance", color=LOW)


def fig_swarm(ds: Dataset, var=False, max_points=2500, seed=0):
    idx = shap_rows(ds)
    if len(idx) > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    S = ds.shap[idx]
    keys = ds.df["key"].to_numpy()[idx]
    order = np.argsort(-np.abs(S).mean(0))
    n = len(order)
    fig, ax = plt.subplots(figsize=(10, 8))
    rng = np.random.default_rng(1)
    cmap = LinearSegmentedColormap.from_list("shap", [LOW, HIGH])
    for row, i in enumerate(order):
        x = S[:, i]
        v = (keys >> i) & 1
        # simple beeswarm: spread points sharing an x bin vertically
        bins = np.round(x / (np.ptp(S) / 120 + 1e-12)).astype(int)
        off = np.zeros(len(x))
        for b in np.unique(bins):
            m = np.where(bins == b)[0]
            k = np.arange(len(m))
            off[m] = ((k + 1) // 2) * np.where(k % 2, 1, -1) * .035
        off = np.clip(off, -.4, .4) + rng.uniform(-.01, .01, len(x))
        y = n - 1 - row + off
        ax.scatter(x, y, c=v, cmap=cmap, vmin=0, vmax=1, s=14 if len(x) < 600 else 6, alpha=.85, linewidths=0)
    ax.set_yticks(range(n), [lab(FEATURES[i], var) for i in order][::-1])
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("SHAP value (impact on model output)")
    ax.grid(axis="y", visible=True, ls=":")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=.03, pad=.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low (0)", "High (1)"])
    cb.set_label("Feature value")
    ax.set_title("SHAP Summary Plot — Random Forest")
    fig.tight_layout()
    return fig


def fig_probability(ds: Dataset, var=False):
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.hist(ds.df.p, bins=20, color=BLUE, edgecolor="white")
    ax.axvline(.5, color="#222222", ls="--", lw=1.4)
    ax.text(.505, ax.get_ylim()[1] * .95, "Threshold 0.5", va="top")
    ax.set_xlabel("Predicted Probability of Partial-Churn Risk")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Distribution of Predicted Partial-Churn Risk Probabilities")
    fig.tight_layout()
    return fig


FIGURES = [
    ("01_risk_class_distribution", "Distribution of partial-churn risk classes", fig_class),
    ("02_tenure_distribution", "Distribution of customer tenure", fig_tenure),
    ("03_model_roc_comparison", "ROC curve comparison of candidate models", fig_roc),
    ("04_confusion_matrix", "Confusion matrix", fig_cm),
    ("05_random_forest_feature_importance", "Random Forest feature importance", fig_rf_importance),
    ("06_permutation_feature_importance", "Permutation feature importance — Random Forest", fig_permutation),
    ("07_shap_summary_plot", "SHAP summary plot — Random Forest", fig_swarm),
    ("08_shap_global_bar_plot", "Mean absolute SHAP importance", fig_shap_bar),
    ("09_risk_probability_distribution", "Distribution of predicted partial-churn risk probabilities", fig_probability),
]


def png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def zip_all(ds: Dataset, var: bool, cm_choice: str, captions: dict, suffix: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        lines = []
        for i, (fname, title, fn) in enumerate(FIGURES, start=1):
            fig = fn(ds, var, cm_choice) if fn is fig_cm else fn(ds, var)
            z.writestr(f"{fname}{suffix}.png", png(fig))
            lines.append(f"Figure {i}. {title}. {captions.get(fname, '')}")
        z.writestr("captions.txt", "\r\n\r\n".join(lines))
    return buf.getvalue()
