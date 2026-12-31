"""Filling rules agreed with the clinicians, applied before any imputation.

Some gaps are not unknown: a genotype never changes and a diagnosis persists.
These rules copy such values between the visits of the same patient, and leave
the visit-specific measurements for the imputation strategies.
"""

import pandas as pd

from .config import DATE, ID

# Facts about the patient: the same at every visit.
FIXED_COLUMNS = [
    "Diagnosis (age)",
    "Stem Cell Transplantation (age)",
    "Death (age)",
    "Death (date)",
    "Cause of Death",
    "First Transfusion (age)",
    "Start of Chelation (age)",
    "Start of Chelation (date)",
    "Blood group",
    "Blood group (date)",
    "Phenotype",
    "Phenotype Kell",
    "Genotype",
    "HB at diagnosis",
    "HBA2 at diagnosis",
    "HBF at diagnosis",
    "MCH at diagnosis",
    "MCV at diagnosis",
    "Immunization",
]

# Valid until the next measurement.
CARRIED_FORWARD = ["Height", "Weight"]


def apply_clinical_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the gaps that the clinical rules can resolve within each patient."""
    df = df.sort_values([ID, DATE], kind="stable").copy()
    fixed = [c for c in df if c in FIXED_COLUMNS or "(status)" in c]
    forward = [c for c in df if c in CARRIED_FORWARD or "(disappearance date)" in c]
    backward = [c for c in df if "(occurrence date)" in c]

    def with_gaps(columns):
        return [c for c in columns if df[c].isna().any()]

    if cols := with_gaps(fixed):
        df[cols] = df.groupby(ID)[cols].ffill()
        df[cols] = df.groupby(ID)[cols].bfill()
    if cols := with_gaps(forward):
        df[cols] = df.groupby(ID)[cols].ffill()
    if cols := with_gaps(backward):
        df[cols] = df.groupby(ID)[cols].bfill()
    return df
