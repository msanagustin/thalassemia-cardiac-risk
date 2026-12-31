"""Clinical feature engineering without information from the future."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from .config import (
    DATE,
    FUTURE_COLUMNS,
    ID,
    NOMINAL_COLUMNS,
    OUTCOME_PREFIXES,
    TARGET,
    TARGET_PROXY,
    TARGET_PROXY_PREFIX,
    ZERO_IS_MISSING,
)

STATUS = "(status)"
OCCURRENCE = "(occurrence date)"


def clean_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible zeros into NaN and fix weights missing a decimal point."""
    df = df.copy()
    cols = [c for c in ZERO_IS_MISSING if c in df]
    df[cols] = df[cols].replace(0, np.nan)
    if "Weight" in df:
        df["Weight"] = df["Weight"].where(~(df["Weight"] > 200), df["Weight"] / 10)
    return df


def date_diagnoses(df: pd.DataFrame) -> pd.DataFrame:
    """Set each diagnosis flag to 1 only from its occurrence date onwards.

    In the registry the flag is constant per patient, so it reveals diagnoses
    years before they happen. Flags with no usable date become 0.
    """
    df = df.copy()
    for col in [c for c in df.columns if STATUS in c]:
        date_col = col.replace(STATUS, OCCURRENCE)
        if date_col not in df:
            continue
        occurred = pd.to_datetime(df[date_col], errors="coerce")
        df[col] = ((df[col] == 1) & (df[DATE] >= occurred)).astype(int)
    return df


def add_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """BMI and years since diagnosis, first transfusion and chelation."""
    df = df.copy()
    if {"Weight", "Height"} <= set(df):
        bmi = df["Weight"] / (df["Height"] / 100) ** 2
        df["BMI"] = bmi.where(bmi.between(5, 100))
    since = {
        "Disease_duration": "Diagnosis (age)",
        "Years_since_first_transfusion": "First Transfusion (age)",
        "Years_since_chelation": "Start of Chelation (age)",
    }
    for new, start in since.items():
        if start in df:
            # Negative means the event has not happened yet at this visit.
            years = df["Age"] - df[start]
            df[new] = years.clip(lower=0)
            df[start] = df[start].where(years >= 0)
    return df


def build_features(df: pd.DataFrame, include_target_proxy: bool = False) -> pd.DataFrame:
    """Return ID, DATE, TARGET and the numeric predictors.

    `include_target_proxy` puts back the heart disease flag as it appears in the
    registry. It exists only to show how much that column inflates the metrics.
    """
    proxy = df[TARGET_PROXY] if include_target_proxy else None

    df = date_diagnoses(clean_measurements(df))
    df = add_clinical_features(df)
    drop = [
        c
        for c in df
        if c in FUTURE_COLUMNS or c.startswith((TARGET_PROXY_PREFIX, *OUTCOME_PREFIXES))
    ]
    df = df.drop(columns=drop)

    keys = df[[ID, DATE, TARGET]]
    predictors = df.drop(columns=[ID, DATE, TARGET]).select_dtypes("number")
    if proxy is not None:
        predictors[TARGET_PROXY] = proxy
    return pd.concat([keys, predictors.astype(np.float32)], axis=1)


def add_lab_history(df: pd.DataFrame, sparse: list[str]) -> pd.DataFrame:
    """Replace sparse tests by their last known value and running mean.

    Only the current and earlier records of the same patient are used.
    """
    tests = df.sort_values([ID, DATE], kind="stable").groupby(ID)[sparse]
    last = tests.ffill().add_suffix(" (last known)")
    mean = tests.expanding().mean().droplevel(0).add_suffix(" (mean so far)")
    history = pd.concat([last, mean], axis=1).astype(np.float32)
    return pd.concat([df.drop(columns=sparse), history.reindex(df.index)], axis=1)


def last_record_per_quarter(df: pd.DataFrame) -> pd.DataFrame:
    """Thin near-identical records so that frequent visitors do not dominate."""
    quarter = df[DATE].dt.to_period("Q").rename("quarter")
    return df[~pd.concat([df[ID], quarter], axis=1).duplicated(keep="last")]


def encode_nominal(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode unordered codes; missing values get their own category."""
    cols = [c for c in NOMINAL_COLUMNS if c in train]
    if not cols:
        return train, test
    encoder = OneHotEncoder(
        handle_unknown="ignore", sparse_output=False, dtype=np.float32
    ).set_output(transform="pandas")
    encoder.fit(train[cols])
    return tuple(
        pd.concat([part.drop(columns=cols), encoder.transform(part[cols])], axis=1)
        for part in (train, test)
    )
