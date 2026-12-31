"""Reproduce the metrics reported in the thesis, errors included.

    python reproduce_thesis.py --data data/registry.xlsx --strategies none simple linear

This keeps the original feature set, in which `425.8 Heart Disease (status)` is
a predictor and leaks the label. Use `run_pipeline.py` for the corrected study.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from thalassemia import data, modeling
from thalassemia.config import DATE, ID, RESULTS, SEED, TARGET

LIMIT = 1e6
KNN_K = 31  # selected in the thesis among 11, 31 and 51


def original_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["BMI"] = df["Weight"] / ((df["Height"] / 100) ** 2)
    df["Disease_duration"] = df["Age"] - df["Diagnosis (age)"]
    df["Years_since_first_transfusion"] = df["Age"] - df["First Transfusion (age)"]
    df["Years_since_chelation"] = df["Age"] - df["Start of Chelation (age)"]
    status = [c for c in df if "(status)" in c]
    df[status] = df[status].fillna(0).astype(int)
    return df


def clean(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).clip(-LIMIT, LIMIT).astype(np.float32)


def numeric_only(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[ID, DATE, TARGET]).select_dtypes("number")
    return pd.concat([df[[ID, DATE, TARGET]], clean(X)], axis=1)


def linear(df: pd.DataFrame) -> pd.DataFrame:
    df = numeric_only(df)
    cols = df.columns.drop([ID, DATE, TARGET])
    df[cols] = df.groupby(ID)[cols].transform(
        lambda s: s.interpolate(method="linear").ffill().bfill()
    )
    df[cols] = df[cols].fillna(df[cols].median())
    return df


def original_knn(X, X_ref, ids, ref_ids):
    """Same-patient visits are discarded after the search, as in the thesis."""
    ref_filled = np.nan_to_num(X_ref, nan=0.0)
    rows = np.flatnonzero(np.isnan(X).any(axis=1))
    search = NearestNeighbors(n_neighbors=3 * KNN_K, n_jobs=-1).fit(ref_filled)
    near = search.kneighbors(np.nan_to_num(X[rows], nan=0.0), return_distance=False)
    out = np.nan_to_num(X, nan=0.0)
    for row, candidates in zip(rows, near, strict=True):
        valid = candidates[ref_ids[candidates] != ids[row]][:KNN_K]
        gaps = np.flatnonzero(np.isnan(X[row]))
        for col in gaps if len(valid) else []:
            known = X_ref[valid, col]
            known = known[~np.isnan(known)]
            if len(known):
                out[row, col] = known.mean()
    return out


def scaled_imputation(train, test, strategy):
    """Median, KNN and MICE worked on scaled data."""
    train, test = numeric_only(train), numeric_only(test)
    cols = train.columns.drop([ID, DATE, TARGET])
    scaler = StandardScaler().fit(train[cols])
    X_train, X_test = scaler.transform(train[cols]), scaler.transform(test[cols])
    if strategy == "knn":
        ids, test_ids = train[ID].to_numpy(), test[ID].to_numpy()
        filled = (
            original_knn(X_train, X_train, ids, ids),
            original_knn(X_test, X_train, test_ids, ids),
        )
    else:
        if strategy == "simple":
            imputer = SimpleImputer(strategy="median")
        else:
            trees = ExtraTreesRegressor(n_estimators=50, max_depth=10, random_state=SEED, n_jobs=-1)
            imputer = IterativeImputer(
                estimator=trees, max_iter=10, random_state=SEED, skip_complete=True
            )
        filled = imputer.fit_transform(X_train), imputer.transform(X_test)

    binary = [c for c in cols if set(train[c].dropna().unique()) <= {0, 1}]
    parts = []
    for part, X in zip((train, test), filled, strict=True):
        part = part.copy()
        part[cols] = scaler.inverse_transform(X).astype(np.float32)
        part[binary] = (part[binary] >= 0.5).astype(np.float32)
        parts.append(part)
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--strategies", nargs="+", default=["none", "linear", "simple", "knn", "mice"]
    )
    args = parser.parse_args()

    df = data.load_registry(args.data)
    df = df[data.columns_with_enough_data(df)]
    train, test = (original_features(part) for part in data.split_by_patient(df))

    tables = []
    for strategy in args.strategies:
        if strategy == "none":
            parts = numeric_only(train), numeric_only(test)
        elif strategy == "linear":
            parts = linear(train), linear(test)
        else:
            parts = scaled_imputation(train, test, strategy)
        tables.append(modeling.evaluate(*parts, strategy)[0])

    new = pd.concat(tables)[["Imputation", "Model", "CV_AUC_mean", "Test_AUC", "Recall", "F1"]]
    thesis = pd.read_csv(RESULTS / "metrics_thesis.csv")
    print(
        new.merge(thesis, on=["Imputation", "Model"], suffixes=("", "_thesis")).round(4).to_string()
    )


if __name__ == "__main__":
    main()
