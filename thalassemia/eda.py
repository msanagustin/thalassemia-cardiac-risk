"""Exploratory summary: cohort, missing values and distributions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import DATE, ID, TARGET


def longest_run(mask: pd.Series) -> int:
    """Length of the longest run of consecutive True values."""
    return int(mask.groupby((~mask).cumsum()).sum().max()) if len(mask) else 0


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing share per feature and longest gap within a single patient."""
    rows = []
    for col in df.columns.drop([ID, DATE]):
        gaps = df[col].isna()
        longest = gaps.groupby(df[ID]).agg(longest_run).max() if gaps.any() else 0
        rows.append(
            {"feature": col, "missing_percent": 100 * gaps.mean(), "longest_gap_visits": longest}
        )
    return pd.DataFrame(rows).sort_values("missing_percent", ascending=False)


def cohort_summary(df: pd.DataFrame) -> pd.Series:
    first = df.sort_values([ID, DATE]).groupby(ID).first()
    records = df.groupby(ID).size()
    return pd.Series(
        {
            "patients": len(records),
            "records": len(df),
            "female_patients": int((first["Gender"] == 0).sum()),
            "male_patients": int((first["Gender"] == 1).sum()),
            "median_records_per_patient": records.median(),
            "median_age_first_record": first["Age"].median(),
            "patients_with_cardiac_event": int(df.groupby(ID)[TARGET].max().sum()),
            "positive_records_percent": 100 * df[TARGET].mean(),
        }
    )


def plot_distributions(df: pd.DataFrame, folder: Path) -> None:
    """One figure per numeric feature, using each patient's mean value."""
    folder.mkdir(parents=True, exist_ok=True)
    per_patient = df.groupby(ID)[df.select_dtypes("number").columns.tolist()].mean()
    for col in per_patient:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(per_patient[col].dropna(), bins=30)
        ax.set(xlabel=col, ylabel="Number of patients")
        fig.tight_layout()
        fig.savefig(folder / f"{col.replace('/', '-')}.png")
        plt.close(fig)
