"""Shared state, charts and widgets for the pages."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .core import (FEATURES, ITEMS, LEVEL_COLORS, LEVELS, NAME, Dataset, actions_for, kb, load_model,
                   study_dataset, top_list)

PAGES: dict = {}           # filled by app.py so pages can link to each other
ORANGE, SKY, NAVY = "#ff7a1a", "#4fb3e8", "#10223a"


def pct(v, d=1) -> str:
    return f"{v * 100:.{d}f}%"


def study() -> Dataset:
    if "study" not in st.session_state:
        st.session_state.study = study_dataset()
    return st.session_state.study


def ds() -> Dataset:
    if "ds" not in st.session_state:
        st.session_state.ds = study()
    return st.session_state.ds


def set_ds(new: Dataset):
    cur = ds()
    if new.source == "sim" and cur.source != "sim":
        st.session_state.prev_ds = cur
    st.session_state.ds = new
    for k in [k for k in st.session_state if k.startswith("flt_")]:
        del st.session_state[k]


def leave_sim():
    prev = st.session_state.pop("prev_ds", None)
    st.session_state.ds = prev if prev is not None and prev.source != "sim" else study()


def file_stub(d: Dataset) -> str:
    if d.source == "study":
        return "study-sample"
    stub = "".join(ch if ch.isalnum() else "-" for ch in d.name.rsplit(".", 1)[0])[:40].strip("-")
    return stub or "data"


# ------------------------------------------------------------------ charts
def level_bar(df: pd.DataFrame):
    """Stacked bar of risk levels with counts on the bar; legend drawn by level_legend()."""
    n = max(1, len(df))
    c = pd.DataFrame({"Level": [l.capitalize() for l in LEVELS], "Customers": [int((df.level == l).sum()) for l in LEVELS], "order": range(4)})
    c["Share"] = c.Customers / n
    c["end"] = c.Share.cumsum()
    c["start"] = c.end - c.Share
    c["mid"] = (c.start + c.end) / 2
    scale = alt.Scale(domain=[l.capitalize() for l in LEVELS], range=LEVEL_COLORS)
    bars = alt.Chart(c).mark_bar(height=40).encode(
        x=alt.X("start:Q", axis=None, scale=alt.Scale(domain=[0, 1])), x2="end:Q",
        color=alt.Color("Level:N", scale=scale, legend=None),
        tooltip=["Level", "Customers", alt.Tooltip("Share:Q", format=".1%")])
    text = alt.Chart(c[c.Share >= .07]).mark_text(color=NAVY, fontWeight="bold").encode(x="mid:Q", text="Customers:Q")
    return (bars + text).properties(height=48)


def level_legend(df: pd.DataFrame):
    n = max(1, len(df))
    parts = [f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:18px">'
             f'<span style="width:12px;height:12px;border-radius:3px;background:{col};display:inline-block"></span>'
             f'{l.capitalize()} <b>{int((df.level == l).sum()):,}</b> ({(df.level == l).mean() * 100:.0f}%)</span>'
             for l, col in zip(LEVELS, LEVEL_COLORS)]
    st.markdown("<div style='font-size:14px'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def hbar(data: pd.DataFrame, x: str, y: str, color=ORANGE, fmt=None, xtitle=None, height=None, sort="-x"):
    base = alt.Chart(data).encode(y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=260)))
    bars = base.mark_bar(color=color).encode(x=alt.X(f"{x}:Q", title=xtitle), tooltip=list(data.columns))
    text = base.mark_text(align="left", dx=4, color=NAVY).encode(x=f"{x}:Q", text=alt.Text(f"{x}:Q", format=fmt) if fmt else f"{x}:Q")
    return (bars + text).properties(height=height or max(140, 26 * len(data)))


def probability_hist(df: pd.DataFrame):
    d = df[["p", "level"]].assign(Level=df.level.str.capitalize())
    scale = alt.Scale(domain=[l.capitalize() for l in LEVELS], range=LEVEL_COLORS)
    bars = alt.Chart(d).mark_bar().encode(
        x=alt.X("p:Q", bin=alt.Bin(maxbins=20, extent=[0, 1]), title="Predicted risk probability", axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Customers"), color=alt.Color("Level:N", scale=scale, legend=None))
    rule = alt.Chart(pd.DataFrame({"x": [.5]})).mark_rule(strokeDash=[5, 4], color=NAVY).encode(x="x:Q")
    return (bars + rule).properties(height=220)


def agreement_gap(df: pd.DataFrame):
    rows = []
    for f in ITEMS:
        for g, sub in (("Predicted at risk", df[df.pred == 1]), ("Not at risk", df[df.pred == 0])):
            v = sub[f].dropna()
            if len(v):
                rows.append({"Statement": NAME[f], "Group": g, "Agree": float((v == "A").mean())})
    d = pd.DataFrame(rows)
    if d.empty or d.Group.nunique() < 2:
        return None
    gap = d.pivot(index="Statement", columns="Group", values="Agree")
    order = (gap["Not at risk"] - gap["Predicted at risk"]).abs().sort_values(ascending=False).index.tolist()
    y = alt.Y("Statement:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
    line = alt.Chart(d).mark_line(color="#9aa8b8").encode(x="Agree:Q", y=y, detail="Statement:N")
    pts = alt.Chart(d).mark_circle(size=110, opacity=1).encode(
        x=alt.X("Agree:Q", axis=alt.Axis(format="%"), title="Share who agree", scale=alt.Scale(domain=[0, 1])), y=y,
        color=alt.Color("Group:N", scale=alt.Scale(domain=["Predicted at risk", "Not at risk"], range=[ORANGE, "#1f78b4"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Statement", "Group", alt.Tooltip("Agree:Q", format=".0%")])
    return (line + pts).properties(height=26 * len(order))


def contributions(shap_row: np.ndarray):
    d = pd.DataFrame({"Factor": [NAME[f] for f in FEATURES], "SHAP": shap_row})
    d["Effect"] = np.where(d.SHAP >= 0, "Raises risk", "Lowers risk")
    order = d.reindex(d.SHAP.abs().sort_values(ascending=False).index).Factor.tolist()
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("SHAP:Q", title="Contribution to risk probability"),
        y=alt.Y("Factor:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[ORANGE, "#4fb3e8"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Factor", alt.Tooltip("SHAP:Q", format="+.3f")]).properties(height=26 * len(FEATURES))


# ------------------------------------------------------------------ widgets
def kpi_row(items, per_row: int = 3):
    for start in range(0, len(items), per_row):
        chunk = items[start:start + per_row]
        cols = st.columns(per_row)
        for c, (label, value, help_) in zip(cols, chunk):
            c.metric(label, value, help=help_)


def actions_block(top: list):
    K = kb()
    if not top:
        st.markdown(f"- **No factor raises this customer's risk.** {actions_for([])[0]}")
        return
    st.markdown("\n".join(f"- **{K[f][0]}.** {K[f][1]}" for f in top))


def customer_detail(d: Dataset, idx: int):
    """Full explanation of one customer (idx is the row label in d.df)."""
    r = d.df.loc[idx]
    s = d.shap[idx]
    top = top_list(r)
    st.subheader(f"Customer {r['id']}")
    meta = [r["op"]] if d.has_op else []
    meta += [f"{r['gender'].capitalize() if r['gender'] else 'Gender missing'}",
             f"tenure {r['ten_c'].lower()}" + (f" ({r['ten_y']:g} years)" if pd.notna(r['ten_y']) else "")]
    if "split" in r and isinstance(r.get("split"), str):
        meta.append("in the model's test set" if r["split"] == "test" else "in the model's training set")
    if meta:
        st.caption(", ".join(str(m) for m in meta))
    c1, c2 = st.columns([1, 1.25])
    with c1:
        m1, m2 = st.columns(2)
        m1.metric("Risk probability", pct(r["p"]))
        m2.metric("Risk level", r["level"].capitalize())
        st.markdown(f"**{'Predicted at risk' if r['pred'] else 'Predicted not at risk'}**"
                    + (f". Behaviour score {r['obs_score']:g} of 6, observed {'risk' if r['obs'] else 'non-risk'}." if d.has_obs else "."))
        if r["filled"]:
            st.caption(f"{int(r['filled'])} answers were missing and filled with the study's most common answer.")
        st.markdown("**Recommended actions**")
        actions_block(top)
    with c2:
        st.markdown(f"**Why the model says this.** Starts from the average risk of {load_model()['base']:.3f}; "
                    "orange raises the risk, blue lowers it.")
        st.altair_chart(contributions(s), width="stretch")
    words = {"A": "Agree", "D": "Disagree", "F": "Neutral"}
    rows = []
    for i, f in enumerate(FEATURES):
        if f == "GENDER":
            ans = (r["gender"] or "Missing, filled").capitalize()
        elif f == "TENURE_CLASS_LABEL":
            ans = r["ten_c"].capitalize() + (f" ({r['ten_y']:g} years)" if pd.notna(r["ten_y"]) else "")
        else:
            ans = words.get(r[f], "Missing, filled")
        rows.append({"Factor": NAME[f], "Answer": ans, "Coded": int((r["key"] >> i) & 1), "SHAP": round(float(s[i]), 4)})
    with st.expander("Answers and coded values"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def quality_report(d: Dataset):
    q = d.quality
    kpi_row([("Rows read", f"{q['read']:,}", None), ("Customers scored", f"{q['scored']:,}", None),
             ("Duplicate IDs", f"{q.get('dup', 0):,}", None),
             ("Mostly missing", f"{q.get('low_conf', 0):,}", "Customers with more than half their answers missing or unreadable"),
             ("Observed status", "Yes" if d.has_obs else "No", "Available when all seven behaviour items are present")])
    for n in q.get("notes", []):
        st.markdown(f"- {n}")
    with st.expander("Field-by-field report"):
        t = q["tenure"]
        rows = [{"Field": "Tenure", "Read from": t["column"] or "Not in file, treated as over 6 years",
                 "Missing": t["missing"], "Unreadable values": f"{t['bad']} invalid years or values" if t["bad"] else ""}]
        for r in q["fields"]:
            bad = sorted(r["bad"].items(), key=lambda kv: -kv[1])[:4]
            rows.append({"Field": NAME.get(r["field"], r["field"]), "Read from": r["column"] or "Not in file",
                         "Missing": r["missing"], "Unreadable values": ", ".join(f'"{k}" ({v})' for k, v in bad)})
        for r in q.get("behaviour") or []:
            bad = sorted(r["bad"].items(), key=lambda kv: -kv[1])[:4]
            rows.append({"Field": NAME.get(r["field"], r["field"]), "Read from": r["column"], "Missing": None,
                         "Unreadable values": ", ".join(f'"{k}" ({v})' for k, v in bad)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Missing and unreadable answers are filled with the study's most common answer before scoring.")
