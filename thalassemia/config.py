"""Column names, paths and constants shared by the whole pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"  # row-level files, git-ignored
RESULTS = ROOT / "results"  # aggregate metrics and figures

ID = "Identifier"
DATE = "Date"
TARGET = "new_label"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
MAX_MISSING = 0.40

# new_label == 1 exactly when this flag is 1 and the visit is on or after its
# occurrence date, so it encodes the answer and cannot be a predictor.
TARGET_PROXY = "425.8 Heart Disease (status)"
TARGET_PROXY_PREFIX = "425.8 "

# One value per patient, recorded at an unknown or final moment of follow-up
# ("Status" includes death), or directly counting the years still to come.
FUTURE_COLUMNS = [
    "Status",
    "HCV-RNA (last)",
    "Chelation Therapy",
    "Hydroxyurea Therapy",
    "Anti HCV Therapy",
    "backward_years",
]

# Outcomes that would reveal how the follow-up ended.
OUTCOME_PREFIXES = ("Death", "Stem Cell Transplantation")

# Zero is not a possible measurement here; it stands for "not recorded".
ZERO_IS_MISSING = [
    "Height",
    "Weight",
    "Hb",
    "Blood unit hematocrit",
    "HB at diagnosis",
    "HBA2 at diagnosis",
    "HBF at diagnosis",
    "MCH at diagnosis",
    "MCV at diagnosis",
]

# Integer codes without any order.
NOMINAL_COLUMNS = [
    "Blood group",
    "Genotype",
    "Phenotype",
    "Blood unit preparation type",
]
