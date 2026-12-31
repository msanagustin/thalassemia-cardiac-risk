"""Missing-data strategies. Every parameter is learned from the training set."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import IterativeImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import DATE, ID, SEED, TARGET

KEYS = [ID, DATE, TARGET]
K_CANDIDATES = (11, 31, 51)


def predictors(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in KEYS]


def no_imputation(train, test, n_jobs=-1):
    """Leave the gaps; only models with native NaN support can use this."""
    return train, test


def simple_imputation(train, test, n_jobs=-1):
    """Training-set median of each feature."""
    cols = predictors(train)
    medians = train[cols].median()
    return tuple(p.assign(**p[cols].fillna(medians)) for p in (train, test))


def linear_imputation(train, test, n_jobs=-1):
    """Interpolate between the visits of each patient, then training median.

    Gaps at the ends take the nearest known value. Interpolating uses later
    visits of the same patient, so this strategy is retrospective.
    """
    cols = predictors(train)
    medians = train[cols].median()

    def fill(df):
        df = df.sort_values([ID, DATE], kind="stable")
        gaps = [c for c in cols if df[c].isna().any()]
        if gaps:
            filled = df.groupby(ID)[gaps].transform(
                lambda s: s.interpolate(method="linear", limit_direction="both")
            )
            df = df.assign(**filled)
        return df.assign(**df[cols].fillna(medians))

    return fill(train), fill(test)


def knn_fill(
    X: np.ndarray,
    X_ref: np.ndarray,
    patients: np.ndarray,
    ref_patients: np.ndarray,
    ks: tuple[int, ...],
    n_jobs: int = -1,
) -> dict[int, np.ndarray]:
    """Fill NaNs in standardised data with the mean of the k nearest visits.

    Neighbours always come from other patients. The patient's own visits are
    removed *before* searching: they are so alike that, if removed afterwards,
    almost no neighbours are left.
    """
    ref_filled = np.nan_to_num(X_ref, nan=0.0)  # 0 is the mean after scaling
    results = {k: X.copy() for k in ks}

    for patient in np.unique(patients):
        rows = np.flatnonzero((patients == patient) & np.isnan(X).any(axis=1))
        if len(rows) == 0:
            continue
        others = np.flatnonzero(ref_patients != patient)
        search = NearestNeighbors(n_neighbors=min(max(ks), len(others)), n_jobs=n_jobs)
        search.fit(ref_filled[others])

        # Visits of one patient repeat a lot: search each distinct one once.
        distinct, inverse = np.unique(X[rows], axis=0, return_inverse=True)
        near = search.kneighbors(np.nan_to_num(distinct, nan=0.0), return_distance=False)
        neighbours = X_ref[others[near]]

        for k in ks:
            values = neighbours[:, :k]
            known = ~np.isnan(values)
            count = known.sum(axis=1)
            total = np.where(known, values, 0).sum(axis=1)
            means = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            results[k][rows] = np.where(np.isnan(distinct), means, distinct)[inverse.ravel()]
    return results


def choose_k(X, patients, ks=K_CANDIDATES, share=0.02, n_jobs=-1) -> pd.DataFrame:
    """RMSE of each k when rebuilding a hidden 2% of the observed values."""
    rng = np.random.default_rng(SEED)
    observed = np.flatnonzero(~np.isnan(X))
    hidden = rng.choice(observed, int(len(observed) * share), replace=False)
    masked = X.copy()
    masked.flat[hidden] = np.nan
    filled = knn_fill(masked, masked, patients, patients, ks, n_jobs)
    truth = X.flat[hidden]
    rmse = [float(np.sqrt(np.mean((filled[k].flat[hidden] - truth) ** 2))) for k in ks]
    return pd.DataFrame({"k": ks, "rmse": rmse})


def _round_binary(df, train, cols):
    binary = [c for c in cols if set(train[c].dropna().unique()) <= {0, 1}]
    return df.assign(**(df[binary] >= 0.5).astype(np.float32))


def knn_imputation(train, test, n_jobs=-1):
    """KNN across patients, with k chosen by reconstruction error."""
    cols = predictors(train)
    scaler = StandardScaler().fit(train[cols])
    X_train = scaler.transform(train[cols]).astype(np.float32)
    X_test = scaler.transform(test[cols]).astype(np.float32)
    ids_train, ids_test = train[ID].to_numpy(), test[ID].to_numpy()

    errors = choose_k(X_train, ids_train, n_jobs=n_jobs)
    k = int(errors.loc[errors["rmse"].idxmin(), "k"])
    print(errors.to_string(index=False), f"\nSelected k={k}")

    parts = []
    for part, X, ids in ((train, X_train, ids_train), (test, X_test, ids_test)):
        filled = knn_fill(X, X_train, ids, ids_train, (k,), n_jobs)[k]
        values = pd.DataFrame(scaler.inverse_transform(filled), part.index, cols)
        # Keep the original numbers wherever they were observed.
        parts.append(_round_binary(part.assign(**part[cols].fillna(values)), train, cols))
    return tuple(parts)


def mice_imputation(train, test, n_jobs=-1):
    """Chained equations with extra-trees regressors."""
    cols = predictors(train)
    imputer = IterativeImputer(
        estimator=ExtraTreesRegressor(
            n_estimators=50, max_depth=10, random_state=SEED, n_jobs=n_jobs
        ),
        max_iter=10,
        random_state=SEED,
        skip_complete=True,
    ).fit(train[cols])
    return tuple(
        _round_binary(
            p.assign(**pd.DataFrame(imputer.transform(p[cols]), p.index, cols)), train, cols
        )
        for p in (train, test)
    )


STRATEGIES = {
    "none": no_imputation,
    "simple": simple_imputation,
    "linear": linear_imputation,
    "knn": knn_imputation,
    "mice": mice_imputation,
}
