"""Generate random customers and score them with the same model."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .core import (BEH_ITEMS, Dataset, ITEMS, REFERENCE_YEAR, behaviour_score, score, tenure_class)

METHODS = {
    "realistic": ("Like the study",
                  "Each customer starts as a copy of a random study respondent; the variation setting decides how many answers are re-drawn. Keeps the links between answers."),
    "study": ("Random, study proportions", "Every answer drawn on its own, in the proportions the study found."),
    "custom": ("What-if proportions",
               "Set the share who agree with each statement, for example to see what happens if complaint handling improves."),
    "uniform": ("Fully random", "Every answer equally likely. A stress test: the model's links to behaviour disappear."),
}
UNIFORM = {"A": .4, "F": .2, "D": .4}


def margins(study: pd.DataFrame) -> dict:
    share = lambda s: s.dropna().value_counts(normalize=True).to_dict()
    return {"items": {f: share(study[f]) for f in ITEMS + BEH_ITEMS}, "gender": share(study["gender"]),
            "tenure": study["ten_y"].dropna().to_numpy(),
            "fp": study["PAST_FREQUENCY"].dropna().to_numpy(), "ff": study["FUTURE_FREQUENCY"].dropna().to_numpy(),
            "seg": {c: share(study[c]) for c in study.columns if c.startswith("seg__")}}


def agree_share(study: pd.DataFrame, f: str) -> float:
    v = study[f].dropna()
    return float((v == "A").mean()) if len(v) else 0.0


def _draw(rng, dist: dict, n: int):
    keys = list(dist)
    p = np.array([dist[k] for k in keys], float)
    return np.array(keys, dtype=object)[rng.choice(len(keys), size=n, p=p / p.sum())]


def simulate(study: Dataset, n: int, seed: int, method: str, noise: float = .3, missing: float = 0.0,
             custom: dict | None = None, male: float = .5, new_share: float = .3) -> Dataset:
    rng = np.random.default_rng(seed)
    S = study.df.reset_index(drop=True)
    M = margins(S)
    tpl = rng.integers(0, len(S), n) if method == "realistic" else None

    def take(col: str, draw):
        """Copy the template's answer, re-drawing a share of them (or all, outside realistic mode)."""
        new = draw()
        if tpl is None:
            return new
        base = S[col].to_numpy(dtype=object)[tpl]
        keep = (rng.random(n) >= noise) & pd.notna(base)
        return np.where(keep, base, new)

    df = pd.DataFrame({"id": [f"SIM-{i + 1:0{len(str(n))}d}" for i in range(n)], "op": "TIGO"})
    if method == "custom":
        df["gender"] = np.where(rng.random(n) < male, "MALE", "FEMALE")
        is_new = rng.random(n) < new_share
        new_pool, old_pool = M["tenure"][M["tenure"] <= 3], M["tenure"][M["tenure"] > 3]
        df["ten_y"] = np.where(is_new, rng.choice(new_pool, n), rng.choice(old_pool, n))
    elif method == "uniform":
        df["gender"] = np.where(rng.random(n) < .5, "MALE", "FEMALE")
        df["ten_y"] = rng.integers(1, 26, n).astype(float)
    else:
        df["gender"] = take("gender", lambda: _draw(rng, M["gender"], n))
        df["ten_y"] = take("ten_y", lambda: rng.choice(M["tenure"], n)).astype(float)
    df["ten_c"] = [tenure_class(t) for t in df["ten_y"]]

    for f in ITEMS:
        if method == "uniform":
            dist = UNIFORM
        elif method == "custom":
            base = M["items"][f]
            a = custom[f] / 100
            nf, nd = base.get("F", 0), base.get("D", 0)
            dist = {"A": a, "F": (1 - a) * nf / ((nf + nd) or 1), "D": (1 - a) * nd / ((nf + nd) or 1)}
        else:
            dist = M["items"][f]
        df[f] = take(f, lambda d=dist: _draw(rng, d, n))
    for f in BEH_ITEMS:
        df[f] = _draw(rng, UNIFORM, n) if method == "uniform" else take(f, lambda f=f: _draw(rng, M["items"][f], n))
    for f, key in (("PAST_FREQUENCY", "fp"), ("FUTURE_FREQUENCY", "ff")):
        df[f] = rng.integers(1, 31, n).astype(float) if method == "uniform" else take(f, lambda k=key: rng.choice(M[k], n)).astype(float)
    for c, dist in M["seg"].items():
        df[c] = take(c, lambda d=dist: _draw(rng, d, n))
    if missing > 0:
        for f in ITEMS:
            df.loc[rng.random(n) < missing, f] = None
    for f in ITEMS + BEH_ITEMS + ["gender"]:
        df[f] = df[f].astype(object).where(pd.notna(df[f]), None)
    df["obs_score"] = behaviour_score(df)
    df["obs"] = (df["obs_score"] < 3.5).astype(int)
    df, shap = score(df)

    label = METHODS[method][0].lower()
    q = {"read": n, "scored": n, "dup": 0, "low_conf": int((df["filled"] > 6).sum()),
         "fields": [{"field": f, "column": "Simulated", "missing": int(df[f].isna().sum()) if f != "GENDER" else 0, "bad": {}}
                    for f in ["GENDER"] + ITEMS],
         "tenure": {"column": "Simulated tenure (years)", "missing": 0, "bad": 0},
         "notes": [f"Simulated customers ({label}), seed {seed}. These are not real customers; use them for testing, "
                   "demonstration and what-if analysis only."]}
    settings = {"n": n, "seed": seed, "method": method, "noise": noise, "missing": missing, "custom": custom,
                "male": male, "new_share": new_share}
    return Dataset(f"Simulated data, {n} customers (seed {seed})", "sim", df, shap, True, study.seg_cols, q,
                   ["TIGO"], sim=settings, loaded=datetime.now().strftime("%d %b %Y %H:%M"))


def upload_format(ds: Dataset) -> pd.DataFrame:
    """Simulated customers in the upload format, so they can be imported again."""
    df = ds.df
    out = pd.DataFrame({"S/N": df["id"], "MTANDAO": df["op"], "GENDER": df["gender"],
                        "REGISTRATION": (REFERENCE_YEAR - df["ten_y"]).round().astype("Int64")})
    for f in ITEMS + ["PAST_FREQUENCY", "FUTURE_FREQUENCY"] + BEH_ITEMS:
        out[f] = df[f]
    for c in [c for c in df.columns if c.startswith("seg__")]:
        out[c[5:].upper()] = df[c]
    return out
