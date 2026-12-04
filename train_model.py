"""Rebuild the model files the app uses, from the study data.

Run once before deploying, or whenever the data or model settings change:

    pip install -r requirements-train.txt
    python train_model.py

It reproduces the Chapter Three Random Forest exactly (same encoding, split and
settings as the thesis notebook) and writes:

    model/lookup.npz          risk probability and SHAP values for every possible
                              combination of the 14 binary predictors (2^14 = 16,384)
    model/rf_model.joblib     the trained Random Forest itself
    model/roc_curves.json     ROC curve and confusion matrix of the ten candidate
                              models on the test set
    data/study_customers.csv  the 529 Tigo customers, ready for the app

Because every predictor is binary, the lookup table holds the model's exact output
for any customer, so the app does not need scikit-learn or SHAP to run.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RANDOM_STATE = 42
FEATURES = [
    "GENDER", "HIGH_SWITCHING_ENERGY_TIME", "HIGH_SWITCHING_COST", "VALUE_FOR_MONEY",
    "WIDE_COVERAGE", "CALL_DROPS", "STRONG_SIGNALS", "PROBLEM_SOLVING",
    "EXCEPTIONAL_SERVICE_EXPERIENCE", "GET_THROUGH", "DO_WHAT_THEY_SAY",
    "TIMELY_EFFECTIVE_COMPLAINTS", "FREE_COMPLAINTS", "TENURE_CLASS_LABEL",
]
SERVICE = FEATURES[3:13]
SWITCHING = FEATURES[1:3]
BEHAVIOUR = ["PAST_FREQUENCY", "FUTURE_FREQUENCY", "REDUCE_TRANSACTIONS", "FUTURE_TRANSACTIONS",
             "LOYAL", "FIRST_CHOICE", "SHARE_NEGATIVE_EXPERIENCE"]


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Encoding identical to the thesis notebook."""
    m = df[FEATURES].copy()
    m["GENDER"] = m["GENDER"].map({"FEMALE": 0, "MALE": 1})
    m["TENURE_CLASS_LABEL"] = m["TENURE_CLASS_LABEL"].map({"OLD": 0, "MEDIUM": 0, "NEW": 1})
    for c in SERVICE:
        m[c] = m[c].map({"D": 0, "A": 1, "F": 0})
    for c in SWITCHING:
        m[c] = m[c].map({"D": 1, "A": 0, "F": 0})
    return m


def main():
    import joblib
    import shap
    from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                                  RandomForestClassifier, VotingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    df = pd.read_csv(ROOT / "data" / "study_cleaned.csv")
    m = encode(df)
    modes = {c: int(m[c].mode()[0]) for c in FEATURES}
    for c in FEATURES:
        if m[c].isnull().any():
            m[c] = m[c].fillna(modes[c])
    X, y = m[FEATURES].astype(int), df["CLASS"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_split=5,
                                random_state=RANDOM_STATE, n_jobs=-1).fit(Xtr, ytr)
    p_te = rf.predict_proba(Xte)[:, 1]
    print(f"Random Forest test accuracy {accuracy_score(yte, rf.predict(Xte)):.4f}, "
          f"ROC-AUC {roc_auc_score(yte, p_te):.4f} (thesis: 0.5283, 0.5897)")

    # every combination of the 14 binary predictors
    n = len(FEATURES)
    grid = pd.DataFrame([[(k >> i) & 1 for i in range(n)] for k in range(2 ** n)], columns=FEATURES)
    prob = rf.predict_proba(grid)[:, 1].astype(np.float32)
    explainer = shap.TreeExplainer(rf)
    sv = np.array(explainer.shap_values(grid))
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    ev = np.ravel(explainer.expected_value)
    base = float(ev[1] if ev.size > 1 else ev[0])
    (ROOT / "model").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "model" / "lookup.npz", prob=prob, shap=sv.astype(np.float32), base=base,
                        features=np.array(FEATURES), modes=np.array([modes[c] for c in FEATURES]))
    joblib.dump(rf, ROOT / "model" / "rf_model.joblib", compress=3)
    print(f"Lookup table written: {len(prob)} combinations, base value {base:.4f}")

    # ten candidate models, as in the thesis
    R = RANDOM_STATE
    lr = lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=R))])
    knn = lambda: Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=7))])
    models = {
        "Logistic Regression": lr(), "KNN": knn(), "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=R),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_split=5, random_state=R, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.05, random_state=R),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=R),
        "SVM": SVC(kernel="rbf", probability=True, random_state=R),
        "MLP": Pipeline([("scaler", StandardScaler()), ("model", MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, random_state=R))]),
        "Voting Ensemble": VotingClassifier([("dt", DecisionTreeClassifier(max_depth=5, random_state=R)), ("lr", lr()),
                                             ("gnb", GaussianNB()), ("knn", knn())], voting="soft"),
    }
    curves = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, p)
        curves[name] = {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist(),
                        "auc": round(float(roc_auc_score(yte, p)), 4),
                        "cm": confusion_matrix(yte, model.predict(Xte)).tolist()}
        print(f"  {name:22s} AUC {curves[name]['auc']:.4f}")
    (ROOT / "model" / "roc_curves.json").write_text(json.dumps(curves))

    # the study customers, as the app reads them
    raw = pd.read_csv(ROOT / "data" / "raw_questionnaire.csv")
    raw = raw[raw["MTANDAO"] == "TIGO"].set_index("S/N")
    out = pd.DataFrame({
        "S/N": df["S/N"], "MTANDAO": df["MTANDAO"], "GENDER": df["GENDER"],
        "REGISTRATION": df["REGISTRATION"], "TENURE": df["TENURE"], "TENURE_CLASS_LABEL": df["TENURE_CLASS_LABEL"],
        "UNIVERSITY": df["UNIVERSITY"], "DEGREE": df["DEGREE"], "EARNINGS": df["EARNINGS"], "AGE": df["AGE"],
    })
    for c in FEATURES[1:13]:
        out[c] = df[c]
    for c in BEHAVIOUR:  # behaviour answers as given, strongly agree/disagree merged
        out[c] = df["S/N"].map(raw[c]).replace({"SA": "A", "SD": "D"}).values
    out["TOTAL_SCORE"] = df["TOTAL_SCORE"]
    out["CLASS"] = df["CLASS"]
    out["SPLIT"] = np.where(df.index.isin(Xte.index), "test", "train")
    out.to_csv(ROOT / "data" / "study_customers.csv", index=False)
    print(f"Study customers written: {len(out)} rows, {int((out.SPLIT == 'test').sum())} in the test set")


if __name__ == "__main__":
    main()
