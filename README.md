# Credit Card Approval Prediction

A full-stack machine learning app that predicts whether a credit card
application would be **approved** or **rejected**, based on the schema of
the public *"Credit Card Approval Prediction"* dataset (applicant
demographics, income, employment, housing → approval outcome).

- **Backend / ML**: Python, pandas, scikit-learn (Random Forest), Flask REST API
- **Frontend**: HTML, CSS, vanilla JavaScript — an animated "credit card"
  that updates live as the applicant form is filled out
- **Dataset**: synthetically generated to match the real dataset's columns
  and statistical relationships, so the project runs fully offline. See
  *Using the real dataset* below to swap in the original data.

## Project structure

```
credit-card-approval-prediction/
├── run.py                   # local dev entry point: python run.py
├── requirements.txt
├── vercel.json
├── api/
│   └── index.py              # Vercel serverless entry point
├── src/
│   ├── server.py             # Flask app factory + routes
│   ├── features.py           # shared feature definitions/engineering
│   ├── train.py               # training + evaluation + export
│   └── dataset.py             # synthetic dataset generator
├── data/
│   └── credit_card_approval.csv
├── models/
│   ├── credit_model.joblib    # trained sklearn Pipeline (generated)
│   ├── metrics.json           # evaluation metrics (generated)
│   └── feature_meta.json      # form dropdown options / ranges (generated)
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Generate the dataset (skip if data/credit_card_approval.csv already exists)
python -m src.dataset

# 2. Train the model (skip if models/credit_model.joblib already exists)
python -m src.train

# 3. Run the web app
python run.py
```

Open **http://127.0.0.1:5000** in your browser.

## How it works

1. `src/dataset.py` produces `data/credit_card_approval.csv` with columns
   matching the real dataset (`CODE_GENDER`, `FLAG_OWN_CAR`,
   `AMT_INCOME_TOTAL`, `NAME_EDUCATION_TYPE`, `DAYS_BIRTH`, `DAYS_EMPLOYED`,
   etc.) plus a `TARGET` column (1 = approved, 0 = rejected).
2. `src/features.py` derives `AGE_YEARS` / `YEARS_EMPLOYED` from the
   day-count fields and defines the numeric/categorical feature lists used
   everywhere else, so training and serving can never drift apart.
3. `src/train.py` builds an sklearn `Pipeline` (scaling + one-hot encoding
   + `RandomForestClassifier`), fits it, and exports the pipeline plus
   evaluation metrics and feature importances into `models/`.
4. `src/server.py` (via the `create_app()` factory) loads the pipeline once
   and exposes:
   - `GET /api/meta` — dropdown options and model metrics for the UI
   - `POST /api/predict` — takes an applicant profile as JSON, returns
     `{ prediction, label, probability_approved, confidence_band }`
5. `templates/index.html` + `static/js/script.js` render the form, call
   the API, and animate a credit card whose color and "signal meter"
   reflect the live approval probability.

## Using the real dataset

To swap in the original Kaggle-style data instead of the synthetic
generator:

1. Obtain the `application_record.csv` and `credit_record.csv` files.
2. Merge them on `ID`, and derive a binary `TARGET` from `credit_record.csv`
   (commonly: applicants with any `STATUS` of `2`–`5`, i.e. 60+ days
   overdue, are labeled high-risk / rejected).
3. Save the merged file as `data/credit_card_approval.csv` with the same
   column names used in `src/features.py`.
4. Re-run `python -m src.train` — no other code changes required.

## Retraining

Delete the files in `models/`, then re-run `python -m src.train`.
The Flask app reads these files at startup.

## Notes

- The Random Forest uses `class_weight="balanced"` and reports accuracy,
  precision, recall, F1, ROC AUC, a confusion matrix, and top feature
  importances — all surfaced in the "Model file" section of the UI.
- No applicant data submitted through the form is stored persistently;
  each prediction is kept only in an in-memory list for the running
  process, so it resets on restart/redeploy.
