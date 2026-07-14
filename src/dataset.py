"""
dataset.py
----------
Builds a synthetic dataset that mirrors the schema and statistical shape
of the public "Credit Card Approval Prediction" dataset (the merge of
application_record.csv + credit_record.csv: CODE_GENDER, FLAG_OWN_CAR,
AMT_INCOME_TOTAL, NAME_EDUCATION_TYPE, DAYS_BIRTH, DAYS_EMPLOYED, ...).

A synthetic generator is used here instead of the original files so the
project is self-contained and runnable offline. The relationships between
income, employment length, education, family status, and approval
likelihood are modeled to be realistic enough that the downstream training
pipeline exercises the same logic it would on the real data.

Run:
    python -m src.dataset

Produces:
    data/credit_card_approval.csv
"""

import os

import numpy as np
import pandas as pd

SEED = 42
ROW_COUNT = 15_000

OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "credit_card_approval.csv",
)


def _sample_categoricals(rng: np.random.Generator, n: int) -> dict:
    return {
        "CODE_GENDER": rng.choice(["M", "F"], size=n, p=[0.45, 0.55]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], size=n, p=[0.4, 0.6]),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], size=n, p=[0.65, 0.35]),
        "NAME_INCOME_TYPE": rng.choice(
            ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
            size=n,
            p=[0.5, 0.23, 0.17, 0.09, 0.01],
        ),
        "NAME_EDUCATION_TYPE": rng.choice(
            [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree",
            ],
            size=n,
            p=[0.65, 0.24, 0.07, 0.03, 0.01],
        ),
        "NAME_FAMILY_STATUS": rng.choice(
            ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
            size=n,
            p=[0.63, 0.17, 0.08, 0.07, 0.05],
        ),
        "NAME_HOUSING_TYPE": rng.choice(
            [
                "House / apartment",
                "With parents",
                "Municipal apartment",
                "Rented apartment",
                "Office apartment",
                "Co-op apartment",
            ],
            size=n,
            p=[0.87, 0.05, 0.04, 0.02, 0.01, 0.01],
        ),
        "OCCUPATION_TYPE": rng.choice(
            [
                "Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
                "High skill tech staff", "Accountants", "Medicine staff",
                "Cooking staff", "Security staff", "Cleaning staff",
                "Private service staff", "Low-skill Laborers", "IT staff",
            ],
            size=n,
        ),
    }


def _approval_probability(df: pd.DataFrame) -> np.ndarray:
    """Blend several signals into a 0-1 approval likelihood per row."""
    score = np.zeros(len(df))

    score += np.clip(df["AMT_INCOME_TOTAL"] / 300_000, 0, 1) * 0.35
    score += np.clip(df["YEARS_EMPLOYED"] / 15, 0, 1) * 0.25
    score += np.clip((df["AGE_YEARS"] - 21) / 40, 0, 1) * 0.15

    education_bonus = df["NAME_EDUCATION_TYPE"].map(
        {
            "Academic degree": 0.12,
            "Higher education": 0.08,
            "Incomplete higher": 0.03,
            "Secondary / secondary special": 0.0,
            "Lower secondary": -0.05,
        }
    ).fillna(0.0)
    score += education_bonus

    score += (df["FLAG_OWN_REALTY"] == "Y") * 0.08
    score += (df["FLAG_OWN_CAR"] == "Y") * 0.04
    score += (df["NAME_FAMILY_STATUS"] == "Married") * 0.03

    return np.clip(score, 0.02, 0.98)


def build_dataframe(n_rows: int = ROW_COUNT, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    data = _sample_categoricals(rng, n_rows)
    data["CNT_CHILDREN"] = rng.poisson(0.5, size=n_rows).clip(0, 6)
    data["AMT_INCOME_TOTAL"] = np.round(
        rng.lognormal(mean=11.7, sigma=0.5, size=n_rows), -2
    )
    data["DAYS_BIRTH"] = -rng.integers(21 * 365, 68 * 365, size=n_rows)
    data["DAYS_EMPLOYED"] = np.where(
        data["NAME_INCOME_TYPE"] == "Pensioner",
        365243,
        -rng.integers(0, 40 * 365, size=n_rows),
    )
    data["FLAG_WORK_PHONE"] = rng.choice([0, 1], size=n_rows, p=[0.8, 0.2])
    data["FLAG_PHONE"] = rng.choice([0, 1], size=n_rows, p=[0.7, 0.3])
    data["FLAG_EMAIL"] = rng.choice([0, 1], size=n_rows, p=[0.9, 0.1])
    data["CNT_FAM_MEMBERS"] = (data["CNT_CHILDREN"] + rng.integers(1, 3, size=n_rows)).clip(1, 9)

    df = pd.DataFrame(data)

    # Age/employment years needed only to compute the synthetic target;
    # the real derived columns are (re)computed later by src.features.
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).round(1)
    employed_years = -df["DAYS_EMPLOYED"] / 365
    df["YEARS_EMPLOYED"] = employed_years.where(df["DAYS_EMPLOYED"] != 365243, 0).clip(lower=0)

    approval_prob = _approval_probability(df)
    df["TARGET"] = rng.binomial(1, approval_prob)

    df = df.drop(columns=["AGE_YEARS", "YEARS_EMPLOYED"])
    return df


def main():
    df = build_dataframe()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df):,} rows -> {OUTPUT_PATH}")
    print(f"Approval rate: {df['TARGET'].mean():.1%}")


if __name__ == "__main__":
    main()
