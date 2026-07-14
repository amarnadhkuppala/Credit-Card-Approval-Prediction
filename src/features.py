"""
features.py
------------
Shared feature definitions and engineering logic for the credit approval
model. Both the training script (src/train.py) and the web server
(src/server.py) import from here so the two stay in sync automatically.
"""

import pandas as pd

# Columns fed straight into the scaler.
NUMERIC_COLUMNS = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AGE_YEARS",
    "YEARS_EMPLOYED",
    "CNT_FAM_MEMBERS",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
]

# Columns fed into the one-hot encoder.
CATEGORICAL_COLUMNS = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

MODEL_FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

# Kaggle's DAYS_EMPLOYED uses this sentinel value for pensioners who have
# no employment record.
_NO_EMPLOYMENT_SENTINEL = 365243


def add_derived_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw day-count columns into human-scale age/tenure years.

    Adds AGE_YEARS and YEARS_EMPLOYED to a copy of the input frame and
    returns it. Leaves the original frame untouched.
    """
    out = raw.copy()

    out["AGE_YEARS"] = (-out["DAYS_BIRTH"] / 365).round(1)

    employed_years = -out["DAYS_EMPLOYED"] / 365
    employed_years = employed_years.where(
        out["DAYS_EMPLOYED"] != _NO_EMPLOYMENT_SENTINEL, 0
    )
    out["YEARS_EMPLOYED"] = employed_years.clip(lower=0).round(1)

    return out


def select_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns the model pipeline expects, in order."""
    return df[MODEL_FEATURE_COLUMNS]
