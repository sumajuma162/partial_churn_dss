"""Excel and CSV exports."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from .core import FEATURES, GENERAL_ACTION, LEVELS, NAME, Dataset, actions_for, kb, top_list


def _safe(v):
    """Stop spreadsheet formula injection from text values."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def results_table(ds: Dataset, df: pd.DataFrame | None = None, shap_cols: bool = True) -> pd.DataFrame:
    df = ds.df if df is None else df
    out = pd.DataFrame({"Customer_ID": df["id"]})
    if ds.has_op:
        out["Operator"] = df["op"]
    out["Gender"] = df["gender"].fillna("")
    out["Tenure_Class"] = df["ten_c"]
    out["Risk_Probability"] = df["p"].round(4)
    out["Risk_Level"] = df["level"]
    out["Predicted"] = df["pred"].map({1: "RISK", 0: "NON RISK"})
    if ds.has_obs:
        out["Behaviour_Score"] = df["obs_score"]
        out["Observed"] = df["obs"].map({1: "RISK", 0: "NON RISK"})
    tops = df.apply(top_list, axis=1)
    for k in range(3):
        out[f"Top_Factor_{k + 1}"] = [t[k] if len(t) > k else "N/A" for t in tops]
    out["Recommended_Actions"] = [" | ".join(actions_for(t)) for t in tops]
    out["Answers_Filled"] = df["filled"]
    if shap_cols:
        S = ds.shap[df.index.to_numpy()]
        for i, f in enumerate(FEATURES):
            out["SHAP_" + f] = S[:, i].round(4)
    return out.map(_safe) if hasattr(out, "map") else out.applymap(_safe)


def action_plan(ds: Dataset) -> pd.DataFrame:
    df = ds.df[ds.df["pred"] == 1]
    K = kb()
    rows = {}
    for _, r in df.iterrows():
        for f in (top_list(r) or ["_"]):
            rows.setdefault(f, []).append(r)
    out = []
    for f, rs in rows.items():
        lv = [x["level"] for x in rs]
        out.append({"Recommended action": GENERAL_ACTION if f == "_" else K[f][1],
                    "Issue it addresses": "No single factor" if f == "_" else K[f][0], "Factor": f,
                    "At-risk customers": len(rs), "Very high": lv.count("VERY HIGH"), "High": lv.count("HIGH"),
                    "Customer IDs": ", ".join(str(x["id"]) for x in rs)})
    return pd.DataFrame(out).sort_values("At-risk customers", ascending=False).reset_index(drop=True) if out else pd.DataFrame()


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def workbook(ds: Dataset) -> bytes:
    df = ds.df
    n = len(df)
    kind = {"sim": "SIMULATED: not real customers", "study": "Study sample", "file": "Uploaded file"}[ds.source]
    summary = [["Partial-churn retention DSS: results", ""], ["Data", ds.name], ["Data type", kind],
               ["Generated", datetime.now().strftime("%d %b %Y %H:%M")],
               ["Model", "Random Forest (300 trees, depth 8), trained on 529 Tigo customers"],
               ["At-risk threshold", "probability above 0.5"], ["", ""],
               ["Customers scored", n], ["Predicted at risk", int(df.pred.sum())],
               ["Share at risk", round(df.pred.mean(), 4)], ["Average risk probability", round(df.p.mean(), 4)], ["", ""],
               ["Risk level", "Customers"]] + [[l.capitalize(), int((df.level == l).sum())] for l in LEVELS]
    if ds.has_obs:
        summary += [["", ""], ["Observed at risk", int(df.obs.sum())],
                    ["Agreement with observed status", round(float((df.obs == df.pred).mean()), 4)]]
    q = ds.quality
    dq = [["Rows in file", q["read"]], ["Customers scored", q["scored"]], ["Duplicate IDs", q.get("dup", 0)],
          ["Mostly missing answers", q.get("low_conf", 0)], ["", ""],
          ["Tenure read from", q["tenure"]["column"] or "Not in file"], ["Tenure missing", q["tenure"]["missing"]],
          ["Tenure invalid", q["tenure"]["bad"]], ["", ""]]
    dq_fields = pd.DataFrame([{"Field": NAME.get(r["field"], r["field"]), "Read from": r["column"] or "Not in file",
                               "Missing": r["missing"], "Unreadable values": "; ".join(f"{k} ({v})" for k, v in r["bad"].items())}
                              for r in q["fields"]])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name="Summary", index=False, header=False)
        results_table(ds, df.sort_values("p", ascending=False)).to_excel(xw, sheet_name="Customer results", index=False)
        plan = action_plan(ds)
        if len(plan):
            plan.drop(columns="Factor").to_excel(xw, sheet_name="Action plan", index=False)
        pd.DataFrame(dq + [[t, ""] for t in q.get("notes", [])]).to_excel(xw, sheet_name="Data quality", index=False, header=False)
        dq_fields.to_excel(xw, sheet_name="Data quality", index=False, startrow=len(dq) + len(q.get("notes", [])) + 1)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width + 2))
    return buf.getvalue()
