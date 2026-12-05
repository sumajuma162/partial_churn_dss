# Retention DSS for partial churners

A decision support system that scores mobile customers for **partial-churn risk**, explains each score, and recommends retention actions. It is built on the Random Forest from Chapter Three of the thesis (529 Tigo customers, 14 predictors) and runs as a Streamlit web app.

## What the app does

| Page | Purpose |
|---|---|
| Dashboard | Share at risk, risk levels, main reasons, agreement gaps, risk by segment, action plan, customers to contact first, model check |
| Customers | Searchable, filterable risk register; select a customer for the SHAP explanation and actions; Excel/CSV download |
| Results figures | The nine thesis figures drawn from the active data, 300-dpi PNG downloads and a ZIP with captions |
| Simulate | Generate random customers (like the study, random, what-if proportions or fully random), see the results, use them across the app |
| Data import | Upload CSV or Excel, check column matching, review a data quality report, then score the whole file |
| Assess one customer | Enter one customer's answers and see the risk, explanation and actions live; behaviour-score calculator |
| Model evidence | Ten-model comparison, confusion matrix, ROC curves, chi-square and odds ratios, importance, association rules, VIF |
| Interventions | Edit the knowledge base that maps risk factors to actions |

## Run it on your computer

Needs Python 3.10 or newer.

```bash
cd partial_churn_dss
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Deploy on Streamlit Community Cloud (free)

1. **Put the project on GitHub.** Create a new repository (choose **Private**, see the note on data below), then upload the contents of this folder so that `app.py` sits at the top of the repository. With Git:
   ```bash
   cd partial_churn_dss
   git init
   git add .
   git commit -m "Retention DSS"
   git branch -M main
   git remote add origin https://github.com/<your-account>/retention-dss.git
   git push -u origin main
   ```
2. **Sign in** at https://share.streamlit.io with your GitHub account and allow it to access the repository.
3. Click **Create app**, then **Deploy a public app from GitHub**, and fill in:
   - Repository: `<your-account>/retention-dss`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: choose a name, for example `retention-dss`
4. Open **Advanced settings**:
   - Python version: **3.12**
   - Secrets: paste `APP_PASSWORD = "your-strong-password"` if you want the app to ask for a password (recommended).
5. Click **Deploy**. The first build takes a few minutes. Your app is then live at `https://<your-app-name>.streamlit.app`.

Any later `git push` to `main` redeploys the app automatically.

### Keep the data private

The `data/` folder holds the survey responses. If the repository is public, anyone can download them.
- Use a **private** GitHub repository.
- In the app's **Settings → Sharing** on Streamlit Community Cloud, choose **Only specific people can view this app** and add their emails, or set `APP_PASSWORD` in Secrets.

## Other ways to host it

- **Any server with Python:** `pip install -r requirements.txt`, then `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`, behind your organisation's web server and sign-in.
- **Docker:** use a `python:3.12-slim` image, copy the folder, `pip install -r requirements.txt`, and run the command above.

## Rebuild the model

The app reads pre-computed model files, so it does not need scikit-learn to run. To rebuild them, for example after changing the data or the Random Forest settings:

```bash
pip install -r requirements-train.txt
python train_model.py
```

It reproduces the thesis model (test accuracy 0.5283, ROC-AUC 0.5897) and rewrites:
- `model/lookup.npz`: the risk probability and SHAP values for every possible combination of the 14 binary predictors (16,384). Because every predictor is binary, this table is the model's exact output for any customer.
- `model/rf_model.joblib`: the trained Random Forest.
- `model/roc_curves.json`: ROC curves and confusion matrices of the ten candidate models.
- `data/study_customers.csv`: the 529 study customers in the app's format.

The tables in `model/results/` are copied from the thesis notebook's outputs.

## Project structure

```
app.py                 navigation, optional password, sidebar
views/                 one file per page
dss/core.py            encoding, scoring, explanations, data import, knowledge base
dss/simulate.py        random customer generator
dss/figures.py         the nine thesis figures (matplotlib)
dss/exports.py         Excel and CSV exports
dss/ui.py              shared charts and widgets
model/                 model files and thesis result tables
data/                  raw questionnaire, cleaned study data, study customers
train_model.py         rebuilds the model files
.streamlit/config.toml theme and upload limit (50 MB)
```

## Things to know

- **Scores rank customers; they are not verdicts.** All ten models were only modestly better than chance on the test set (best AUC 0.65; the Random Forest used here, 0.59). Gaussian Naive Bayes ranked first; the system keeps the Random Forest because the thesis built the DSS on it.
- **The model was trained on Tigo customers.** Other operators can be scored but are labelled less reliable.
- **Missing answers** are filled with the study's most common answer, which for most items is "not agree", so blanks push risk up.
- **Question wording** on the Assess page paraphrases the variable names; replace `STATEMENT` in `dss/core.py` with the questionnaire's exact wording.
- **Only the study's variables are used**: gender, tenure and the twelve service items (plus the operator and behaviour items when present). University, degree, earnings, age and similar columns are ignored, as in the analysis, because their categories are heavily unbalanced (for example 98.5% of respondents are aged 18-35).
- **Tenure** is counted from the registration year to the reference year 2024, as in the study; the import page lets you change the year.
- **Sessions:** uploaded data, simulations, saved assessments and knowledge-base edits live in the user's session and are gone after a browser refresh. To change the default actions for everyone, edit `KB_DEFAULT` in `dss/core.py`.
