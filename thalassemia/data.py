"""Loading, patient-level split and missingness filter."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATE, ID, MAX_MISSING, SEED, TARGET, TEST_SIZE


def load_registry(path: str | Path) -> pd.DataFrame:
    """Read the registry (.xlsx or .csv), sorted by patient and visit date."""
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        df = pd.read_excel(path, engine="calamine")
    df.columns = df.columns.str.strip()

    missing = {ID, DATE, TARGET} - set(df.columns)
    if missing:
        raise ValueError(f"Required columns not found: {sorted(missing)}")

    df[DATE] = pd.to_datetime(df[DATE])
    return df.sort_values([ID, DATE], kind="stable").reset_index(drop=True)


def split_by_patient(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split that keeps all the visits of a patient on the same side.

    Stratified by the label of each patient's last visit.
    """
    labels = df.sort_values([ID, DATE], kind="stable").groupby(ID)[TARGET].last()
    train_ids, _ = train_test_split(
        labels.index, test_size=TEST_SIZE, random_state=SEED, stratify=labels
    )
    in_train = df[ID].isin(train_ids)
    return df[in_train].reset_index(drop=True), df[~in_train].reset_index(drop=True)


def columns_with_enough_data(train: pd.DataFrame, max_missing: float = MAX_MISSING) -> list[str]:
    """Columns with at most `max_missing` missing values in the training set."""
    share = train.isna().mean()
    return [c for c in train.columns if c in (ID, DATE, TARGET) or share[c] <= max_missing]
