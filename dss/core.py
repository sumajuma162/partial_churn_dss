"""Model, encoding, scoring, explanations and data import for the Retention DSS."""
from __future__ import annotations

import io
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_YEAR = 2024

FEATURES = [
    "GENDER", "HIGH_SWITCHING_ENERGY_TIME", "HIGH_SWITCHING_COST", "VALUE_FOR_MONEY",
    "WIDE_COVERAGE", "CALL_DROPS", "STRONG_SIGNALS", "PROBLEM_SOLVING",
    "EXCEPTIONAL_SERVICE_EXPERIENCE", "GET_THROUGH", "DO_WHAT_THEY_SAY",
    "TIMELY_EFFECTIVE_COMPLAINTS", "FREE_COMPLAINTS", "TENURE_CLASS_LABEL",
]
ITEMS = FEATURES[1:13]                      # the twelve questionnaire items used by the model
SWITCHING = ["HIGH_SWITCHING_ENERGY_TIME", "HIGH_SWITCHING_COST"]
BEHAVIOUR = ["PAST_FREQUENCY", "FUTURE_FREQUENCY", "REDUCE_TRANSACTIONS", "FUTURE_TRANSACTIONS",
             "LOYAL", "FIRST_CHOICE", "SHARE_NEGATIVE_EXPERIENCE"]
BEH_ITEMS = BEHAVIOUR[2:]
LEVELS = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]
LEVEL_COLORS = ["#bfe3f7", "#4fb3e8", "#ffb37a", "#ff7a1a"]

NAME = {
    "GENDER": "Gender (male)", "HIGH_SWITCHING_ENERGY_TIME": "Switching time and effort",
    "HIGH_SWITCHING_COST": "Switching cost", "VALUE_FOR_MONEY": "Value for money",
    "WIDE_COVERAGE": "Wide coverage", "CALL_DROPS": "Call drops", "STRONG_SIGNALS": "Strong signals",
    "PROBLEM_SOLVING": "Problem solving", "EXCEPTIONAL_SERVICE_EXPERIENCE": "Exceptional service",
    "GET_THROUGH": "Getting through to care", "DO_WHAT_THEY_SAY": "Keeps promises",
    "TIMELY_EFFECTIVE_COMPLAINTS": "Timely complaint handling", "FREE_COMPLAINTS": "Free to complain",
    "TENURE_CLASS_LABEL": "New customer (3 years or less)", "PAST_FREQUENCY": "Past usage frequency",
    "FUTURE_FREQUENCY": "Expected future frequency", "REDUCE_TRANSACTIONS": "Will reduce transactions",
    "FUTURE_TRANSACTIONS": "Will keep transacting", "LOYAL": "Loyal", "FIRST_CHOICE": "First choice",
    "SHARE_NEGATIVE_EXPERIENCE": "Shares negative experience",
}
STATEMENT = {
    "HIGH_SWITCHING_ENERGY_TIME": "Switching to another network would take a lot of my time and energy.",
    "HIGH_SWITCHING_COST": "Switching to another network would cost me a lot.",
    "VALUE_FOR_MONEY": "The network gives me value for money.",
    "WIDE_COVERAGE": "The network has wide coverage.",
    "CALL_DROPS": "Call-drop statement (agree is coded as favourable in the study).",
    "STRONG_SIGNALS": "Signals are strong where I use my phone.",
    "PROBLEM_SOLVING": "They solve my problems when I raise them.",
    "EXCEPTIONAL_SERVICE_EXPERIENCE": "I have had exceptional service from them.",
    "GET_THROUGH": "It is easy to get through to customer care.",
    "DO_WHAT_THEY_SAY": "They do what they say they will do.",
    "TIMELY_EFFECTIVE_COMPLAINTS": "They handle my complaints on time and effectively.",
    "FREE_COMPLAINTS": "I feel free to complain to them.",
    "REDUCE_TRANSACTIONS": "I plan to reduce my transactions with this network.",
    "FUTURE_TRANSACTIONS": "I will keep transacting with this network in future.",
    "LOYAL": "I am loyal to this network.",
    "FIRST_CHOICE": "This network is my first choice.",
    "SHARE_NEGATIVE_EXPERIENCE": "I share my negative experiences of this network with others.",
}
KB_DEFAULT = {
    "HIGH_SWITCHING_ENERGY_TIME": ("High switching effort/time", "Simplify service migration, account management and support procedures."),
    "HIGH_SWITCHING_COST": ("High switching-cost concern", "Provide retention benefits and reduce perceived switching barriers."),
    "VALUE_FOR_MONEY": ("Low value-for-money perception", "Offer a targeted value-enhancement bundle or appropriate loyalty offer."),
    "WIDE_COVERAGE": ("Poor coverage perception", "Investigate network coverage gaps and prioritize affected areas."),
    "CALL_DROPS": ("Frequent call-drop experience", "Prioritize technical investigation of call-drop incidents."),
    "STRONG_SIGNALS": ("Weak signal perception", "Investigate signal-strength problems and prioritize network improvement."),
    "PROBLEM_SOLVING": ("Poor problem-solving experience", "Escalate unresolved service issues to priority customer support."),
    "EXCEPTIONAL_SERVICE_EXPERIENCE": ("Weak exceptional-service experience", "Provide enhanced and personalized customer-service support."),
    "GET_THROUGH": ("Difficulty getting through to the provider", "Provide faster and more accessible customer-support channels."),
    "DO_WHAT_THEY_SAY": ("Perceived inconsistency in promises", "Improve service reliability and consistency between promises and delivery."),
    "TIMELY_EFFECTIVE_COMPLAINTS": ("Complaint-resolution concern", "Provide timely complaint follow-up and escalation."),
    "FREE_COMPLAINTS": ("Complaint accessibility concern", "Improve accessibility and responsiveness of complaint channels."),
    "GENDER": ("Gender-related segmentation signal", "Use the finding for responsible service segmentation rather than discriminatory treatment."),
    "TENURE_CLASS_LABEL": ("Customer tenure segment", "Apply tenure-sensitive retention and loyalty strategies."),
}
GENERAL_ACTION = "Apply general customer-retention follow-up."


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner=False)
def load_model() -> dict:
    z = np.load(ROOT / "model" / "lookup.npz")
    return {"prob": z["prob"].astype(np.float64), "shap": z["shap"].astype(np.float64),
            "base": float(z["base"]), "modes": dict(zip(FEATURES, z["modes"].tolist()))}


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    r = ROOT / "model" / "results"
    read = lambda n: pd.read_csv(r / n)
    return {
        "models": read("12_model_comparison.csv"), "chi": read("08_chi_square_significance.csv"),
        "odds": read("10_multivariable_logistic_regression_odds_ratios.csv"),
        "fit": read("11_logistic_model_fit_statistics.csv"), "vif": read("06_vif_results.csv"),
        "cv": read("13_random_forest_cross_validation.csv"), "perm": read("15_permutation_feature_importance.csv"),
        "imp": read("17_feature_importance_methods_comparison.csv"), "rules": read("20_readable_association_rules.csv"),
        "roc": json.loads((ROOT / "model" / "roc_curves.json").read_text()),
    }


def kb() -> dict:
    """Intervention knowledge base, with this session's edits."""
    edits = st.session_state.get("kb_edits", {})
    return {f: (issue, edits.get(f, action)) for f, (issue, action) in KB_DEFAULT.items()}


def level_of(p):
    p = np.asarray(p)
    return np.select([p <= .4, p <= .6, p <= .8], LEVELS[:3], LEVELS[3])


# ------------------------------------------------------------------ answers and encoding
ANSWER_MAP = {
    **dict.fromkeys(["SA", "A", "AGREE", "STRONGLY_AGREE", "STRONGLYAGREE", "YES", "NAKUBALI", "NAKUBALI_SANA",
                     "KUBALI", "NAKUBALI_KABISA", "5", "4"], "A"),
    **dict.fromkeys(["F", "N", "NEUTRAL", "NOT_SURE", "UNDECIDED", "SIJUI", "KAWAIDA", "SINA_UHAKIKA", "3"], "F"),
    **dict.fromkeys(["D", "SD", "DISAGREE", "STRONGLY_DISAGREE", "STRONGLYDISAGREE", "NO", "SIKUBALI",
                     "SIKUBALI_KABISA", "SIKUBALI_SANA", "2", "1"], "D"),
}
GENDER_MAP = {**dict.fromkeys(["MALE", "M", "MAN", "ME", "MWANAUME", "1"], "MALE"),
              **dict.fromkeys(["FEMALE", "F", "WOMAN", "KE", "MWANAMKE", "0"], "FEMALE")}


def norm_token(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = re.sub(r"\.0+$", "", str(v).strip().upper())
    return re.sub(r"[^A-Z0-9]+", "_", s).strip("_")


def norm_answer(v):
    """Return (A/F/D or None, unreadable flag)."""
    t = norm_token(v)
    if not t:
        return None, False
    a = ANSWER_MAP.get(t)
    return a, a is None


def norm_gender(v):
    t = norm_token(v)
    if not t:
        return None, False
    g = GENDER_MAP.get(t)
    return g, g is None


def tenure_class(t):
    if t is None or pd.isna(t) or t < 0:
        return "OLD"           # as in the study: missing or invalid tenure falls in the 'else' class
    return "NEW" if t <= 3 else "MEDIUM" if t <= 6 else "OLD"


def encode(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Encoded predictor matrix (study modes fill gaps) and number of filled answers per row."""
    modes = load_model()["modes"]
    n = len(df)
    X = np.zeros((n, len(FEATURES)), dtype=np.int64)
    filled = np.zeros(n, dtype=np.int64)
    g = df["gender"].map({"MALE": 1, "FEMALE": 0})
    filled += g.isna().to_numpy()
    X[:, 0] = g.fillna(modes["GENDER"]).to_numpy()
    for j, f in enumerate(ITEMS, start=1):
        col = df[f]
        if f in SWITCHING:
            e = col.map({"D": 1, "A": 0, "F": 0})
        else:
            e = col.map({"A": 1, "D": 0, "F": 0})
        filled += e.isna().to_numpy()
        X[:, j] = e.fillna(modes[f]).to_numpy()
    X[:, 13] = (df["ten_c"] == "NEW").astype(int).to_numpy()
    return X, filled


def behaviour_score(df: pd.DataFrame) -> pd.Series:
    """The study's labelling rule: six behaviour answers scored 0, 0.5 or 1."""
    pf = pd.to_numeric(df["PAST_FREQUENCY"], errors="coerce")
    ff = pd.to_numeric(df["FUTURE_FREQUENCY"], errors="coerce")
    s = pd.Series(np.where(pf > ff, 0.0, np.where(pf < ff, 1.0, 0.5)), index=df.index)
    m = lambda c, a, d: df[c].map({"A": a, "D": d}).fillna(0.5)
    return s + m("REDUCE_TRANSACTIONS", 0, 1) + m("FUTURE_TRANSACTIONS", 1, 0) + m("LOYAL", 1, 0) \
        + m("FIRST_CHOICE", 1, 0) + m("SHARE_NEGATIVE_EXPERIENCE", 0, 1)


# ------------------------------------------------------------------ datasets
# Attributes dropped in the study because their categories are unbalanced: never shown as segments.
EXCLUDED_ATTRIBUTES = ("UNIVERSITY", "DEGREE", "EARNINGS")


@dataclass
class Dataset:
    name: str
    source: str                 # study, file or sim
    df: pd.DataFrame
    shap: np.ndarray
    has_obs: bool
    seg_cols: list
    quality: dict
    op_list: list = field(default_factory=list)
    sim: dict | None = None
    loaded: str = ""
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def has_op(self) -> bool:
        return len(self.op_list) > 1 or (len(self.op_list) == 1 and "TIGO" not in self.op_list[0])

    @property
    def label(self) -> str:
        return self.name if self.source != "file" else f"{self.name}, {len(self.df)} customers"


def score(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Add risk probability, level, prediction and top factors; return SHAP matrix."""
    M = load_model()
    X, filled = encode(df)
    key = (X << np.arange(len(FEATURES))).sum(axis=1)
    df = df.copy()
    df["key"], df["filled"] = key, filled
    df["p"] = M["prob"][key]
    df["level"] = level_of(df["p"])
    df["pred"] = (df["p"] > .5).astype(int)
    S = M["shap"][key]
    order = np.argsort(-S, axis=1)[:, :3]
    for k in range(3):
        idx = order[:, k]
        val = S[np.arange(len(df)), idx]
        df[f"top{k + 1}"] = np.where(val > 0, np.array(FEATURES, dtype=object)[idx], None)
    return df, S


def top_list(row) -> list:
    return [row[c] for c in ("top1", "top2", "top3") if isinstance(row[c], str)]


def actions_for(top: list) -> list:
    K = kb()
    a = [K[f][1] for f in top if f in K]
    return a or [GENERAL_ACTION]


@st.cache_data(show_spinner=False)
def _study_frame() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "data" / "study_customers.csv")
    df = pd.DataFrame({"id": s["S/N"].astype(str), "op": "TIGO", "gender": s["GENDER"].where(s["GENDER"].notna(), None),
                       "ten_y": s["TENURE"], "ten_c": s["TENURE_CLASS_LABEL"]})
    for f in ITEMS + BEH_ITEMS:
        df[f] = s[f].where(s[f].isin(["A", "F", "D"]), None)
    for f in ["PAST_FREQUENCY", "FUTURE_FREQUENCY"]:
        df[f] = s[f]
    for c in ["AGE"]:  # UNIVERSITY, DEGREE and EARNINGS were dropped in the study (unbalanced categories)
        df["seg__" + c.title()] = s[c].fillna("(missing)")
    df["obs_score"], df["obs"], df["split"] = s["TOTAL_SCORE"], s["CLASS"], s["SPLIT"]
    return df


def study_dataset() -> Dataset:
    df, S = score(_study_frame())
    q = {"read": len(df), "scored": len(df), "dup": 0, "low_conf": int((df.filled > 6).sum()),
         "fields": [{"field": f, "column": f, "missing": int(df[f].isna().sum() if f != "GENDER" else df.gender.isna().sum()), "bad": {}}
                    for f in ["GENDER"] + ITEMS],
         "tenure": {"column": f"REGISTRATION (reference year {REFERENCE_YEAR})", "missing": int(df.ten_y.isna().sum()), "bad": 0},
         "notes": ["The study's cleaned dataset. Missing answers were filled with the most common answer, as in the analysis."]}
    return Dataset("Study sample, 529 Tigo customers", "study", df, S, True,
                   ["Age"], q, ["TIGO"])


# ------------------------------------------------------------------ data import
FIELDS = (
    [("ID", "Customer ID", ["S_N", "SN", "S_NO", "ID", "CUSTOMER_ID", "CUSTOMER_NO", "CUSTOMER_NUMBER", "CUSTOMER", "MSISDN", "PHONE", "NO"], False, "Customer details"),
     ("OP", "Operator", ["MTANDAO", "OPERATOR", "NETWORK", "PROVIDER", "MNO"], False, "Customer details"),
     ("GENDER", "Gender", ["GENDER", "SEX", "JINSIA"], True, "Customer details"),
     ("REG", "Registration year", ["REGISTRATION", "REGISTRATION_YEAR", "YEAR_REGISTERED", "REG_YEAR", "YEAR_OF_REGISTRATION"], False, "Customer details"),
     ("TENY", "Tenure in years", ["TENURE", "TENURE_YEARS", "YEARS_WITH_OPERATOR"], False, "Customer details"),
     ("TENC", "Tenure class (NEW, MEDIUM, OLD)", ["TENURE_CLASS_LABEL", "TENURE_CLASS"], False, "Customer details")]
    + [(f, NAME[f], [f], True, "Service experience (model inputs)") for f in ITEMS]
    + [(f, NAME[f], [f], False, "Behaviour (optional, for observed status)") for f in BEHAVIOUR]
)


def read_upload(uploaded) -> pd.DataFrame:
    """Read a CSV (comma or semicolon) or the first sheet of an Excel file, all values as text."""
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data), dtype=str)
    else:
        text = data.decode("utf-8-sig", errors="replace")
        first = text.split("\n", 1)[0]
        sep = ";" if first.count(";") > first.count(",") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan}).dropna(how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def auto_map(columns: list) -> dict:
    normed = [norm_token(c) for c in columns]
    out = {}
    for key, _, aliases, _, _ in FIELDS:
        hit = None
        for i, h in enumerate(normed):
            if h in aliases or h.replace("_", "") in [a.replace("_", "") for a in aliases]:
                hit = columns[i]
                break
        out[key] = hit
    return out


def build_from_upload(raw: pd.DataFrame, name: str, mapping: dict, ref_year: int, only_tigo: bool) -> Dataset:
    col = lambda k: raw[mapping[k]] if mapping.get(k) else pd.Series([np.nan] * len(raw), index=raw.index)
    n = len(raw)
    bad = {f: {} for f in ["GENDER"] + ITEMS + BEH_ITEMS}
    notes = []

    def count_bad(f, values, flags):
        for v, b in zip(values, flags):
            if b:
                bad[f][str(v)] = bad[f].get(str(v), 0) + 1

    df = pd.DataFrame(index=raw.index)
    ids = col("ID")
    df["id"] = [re.sub(r"\.0+$", "", str(v).strip()) if pd.notna(v) and str(v).strip() else str(i + 1) for i, v in enumerate(ids)]
    df["op"] = col("OP").fillna("").astype(str).str.strip().str.upper()
    g = [norm_gender(v) for v in col("GENDER")]
    df["gender"] = [x[0] for x in g]
    count_bad("GENDER", col("GENDER"), [x[1] for x in g])

    ten_y, ten_c, ten_missing, ten_bad = [], [], 0, 0
    tc_col, ty_col, rg_col = col("TENC"), col("TENY"), col("REG")
    for i in range(n):
        tc = norm_token(tc_col.iloc[i]) if mapping.get("TENC") else ""
        t = None
        if tc in ("NEW", "MEDIUM", "OLD"):
            pass
        elif mapping.get("TENY") and pd.notna(ty_col.iloc[i]) and str(ty_col.iloc[i]).strip():
            v = pd.to_numeric(str(ty_col.iloc[i]).replace(",", "."), errors="coerce")
            if pd.isna(v) or v < 0:
                ten_bad += 1
            else:
                t = float(v)
            tc = ""
        elif mapping.get("REG") and pd.notna(rg_col.iloc[i]) and str(rg_col.iloc[i]).strip():
            y = pd.to_numeric(str(rg_col.iloc[i]).replace(",", "."), errors="coerce")
            if pd.isna(y) or y > ref_year or y < 1950:
                ten_bad += 1
            else:
                t = float(ref_year - y)
            tc = ""
        else:
            tc = ""
        if not tc and t is None:
            ten_missing += 1
        ten_y.append(t)
        ten_c.append(tc if tc else tenure_class(t))
    df["ten_y"], df["ten_c"] = ten_y, ten_c

    for f in ITEMS:
        a = [norm_answer(v) for v in col(f)]
        df[f] = [x[0] for x in a]
        count_bad(f, col(f), [x[1] for x in a])
    has_obs = all(mapping.get(f) for f in BEHAVIOUR)
    for f in ["PAST_FREQUENCY", "FUTURE_FREQUENCY"]:
        df[f] = pd.to_numeric(col(f).astype(str).str.replace(",", "."), errors="coerce")
    for f in BEH_ITEMS:
        a = [norm_answer(v) for v in col(f)]
        df[f] = [x[0] for x in a]
        if mapping.get(f):
            count_bad(f, col(f), [x[1] for x in a])
    if has_obs:
        df["obs_score"] = behaviour_score(df)
        df["obs"] = (df["obs_score"] < 3.5).astype(int)
    elif any(mapping.get(f) for f in BEHAVIOUR):
        notes.append("Some behaviour columns were found but not all seven, so observed status cannot be calculated.")

    used = {v for v in mapping.values() if v}
    seg_cols = []
    for c in raw.columns:
        if c in used or any(w in str(c).upper() for w in EXCLUDED_ATTRIBUTES):
            continue
        v = raw[c].dropna().astype(str).str.strip().str.upper()
        if v.nunique() >= 2 and v.nunique() <= 25 and len(v) >= .5 * n:
            seg_cols.append(c)
        if len(seg_cols) == 8:
            break
    for c in seg_cols:
        df["seg__" + c] = raw[c].fillna("(blank)").astype(str).str.strip().str.upper()

    has_tigo = df["op"].str.contains("TIGO").any()
    others = int(((df["op"] != "") & ~df["op"].str.contains("TIGO")).sum())
    if only_tigo and has_tigo and others:
        df = df[(df["op"] == "") | df["op"].str.contains("TIGO")]
        notes.append(f"{others} rows from other operators were left out, because the model was trained on Tigo customers.")
    elif others:
        notes.append(f"{others} rows are from operators other than Tigo. The model was trained on Tigo customers, so their scores are less reliable.")
    df = df.reset_index(drop=True)
    df, S = score(df)
    dup = int((df["id"].value_counts() > 1).sum())
    if dup:
        notes.append(f"{dup} customer IDs appear more than once.")
    low = int((df["filled"] > 6).sum())
    if low:
        notes.append(f"{low} customers have more than half of their answers missing or unreadable. Their scores rely mostly on filled-in values.")
    miss = lambda f: int(df["gender"].isna().sum()) if f == "GENDER" else int(df[f].isna().sum())
    tcol = mapping.get("TENC") or mapping.get("TENY") or (f"{mapping['REG']} (reference year {ref_year})" if mapping.get("REG") else None)
    q = {"read": n, "scored": len(df), "dup": dup, "low_conf": low,
         "fields": [{"field": f, "column": mapping.get(f), "missing": miss(f), "bad": bad[f]} for f in ["GENDER"] + ITEMS],
         "behaviour": [{"field": f, "column": mapping.get(f), "bad": bad.get(f, {})} for f in BEHAVIOUR] if has_obs else None,
         "tenure": {"column": tcol, "missing": ten_missing, "bad": ten_bad}, "notes": notes}
    ops = sorted(o for o in df["op"].unique() if o)
    return Dataset(name, "file", df, S, has_obs, seg_cols, q, ops, loaded=datetime.now().strftime("%d %b %Y %H:%M"))


def template_csv() -> bytes:
    head = ["S/N", "MTANDAO", "GENDER", "REGISTRATION"] + ITEMS + BEHAVIOUR
    row = ["1", "TIGO", "FEMALE", "2021"] + ["A"] * len(ITEMS) + ["9", "6", "A", "F", "A", "D", "A"]
    return pd.DataFrame([row], columns=head).to_csv(index=False).encode("utf-8-sig")


# ------------------------------------------------------------------ metrics
def auc(p, y) -> float | None:
    p, y = np.asarray(p, float), np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    if not n1 or not n0:
        return None
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, int)
    o = np.argsort(-p, kind="mergesort")
    p, y = p[o], y[o]
    P, N = y.sum(), len(y) - y.sum()
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.diff(p) != 0, True]
    return np.r_[0, fps[last] / N], np.r_[0, tps[last] / P]
