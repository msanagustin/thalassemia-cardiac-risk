"""Tests on synthetic data: no patient information is needed to run them."""

import numpy as np
import pandas as pd
import pytest

from thalassemia import clinical_rules, data, features, imputation, modeling
from thalassemia.config import DATE, ID, TARGET, TARGET_PROXY

OCCURRENCE = TARGET_PROXY.replace("(status)", "(occurrence date)")


@pytest.fixture
def registry():
    rng = np.random.default_rng(0)
    parts = []
    for i in range(40):
        n = 20
        dates = pd.date_range("2000-01-01", periods=n, freq="180D")
        sick = i % 3 == 0
        parts.append(
            pd.DataFrame(
                {
                    ID: f"P{i:02d}",
                    DATE: dates,
                    "Age": 20 + np.arange(n) // 2,
                    "Diagnosis (age)": 1.0,
                    "Start of Chelation (age)": 25.0,
                    "Height": rng.choice([0, 160.0, 170.0], n),
                    "Weight": rng.choice([0, 55.0, 600.0], n),
                    "Hb": np.where(rng.random(n) < 0.3, np.nan, rng.normal(10, 1, n)),
                    "Blood group": rng.choice([1.0, 2.0, np.nan], n),
                    "Status": 4,
                    "backward_years": np.arange(n)[::-1],
                    "Mostly empty": np.nan,
                    TARGET_PROXY: int(sick),
                    OCCURRENCE: dates[10],
                    "244.8 Hypothyroidism (status)": 1,
                    "244.8 Hypothyroidism (occurrence date)": dates[5],
                    TARGET: ((np.arange(n) >= 10) & sick).astype(int),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def prepared(registry):
    train, test = data.split_by_patient(registry)
    keep = data.columns_with_enough_data(train)
    return features.encode_nominal(
        features.build_features(train[keep]), features.build_features(test[keep])
    )


def test_split_never_shares_patients(registry):
    train, test = data.split_by_patient(registry)
    assert set(train[ID]).isdisjoint(test[ID])
    assert len(train) + len(test) == len(registry)


def test_leaking_columns_are_removed(registry, prepared):
    train, _ = prepared
    assert not [c for c in train if c.startswith("425.8")]
    assert not {"Status", "backward_years", "Mostly empty"} & set(train)
    assert TARGET_PROXY in features.build_features(registry, include_target_proxy=True)


def test_diagnosis_starts_on_its_date(registry):
    built = features.build_features(registry)
    flags = built.loc[built[ID] == "P00", "244.8 Hypothyroidism (status)"].tolist()
    assert flags == [0] * 5 + [1] * 15


def test_impossible_values_are_cleaned(registry):
    built = features.build_features(registry)
    assert (built["Height"].dropna() > 0).all()
    assert built["Weight"].dropna().max() == 60
    assert np.isfinite(built["BMI"].dropna()).all()


def test_chelation_age_is_hidden_until_it_happens(registry):
    built = features.build_features(registry)
    before = built["Age"] < 25
    assert built.loc[before, "Start of Chelation (age)"].isna().all()
    assert (built.loc[before, "Years_since_chelation"] == 0).all()


@pytest.mark.parametrize("strategy", ["simple", "linear", "knn", "mice"])
def test_imputation_fills_gaps_and_keeps_observed_values(prepared, strategy):
    train, test = prepared
    for before, after in zip(
        prepared, imputation.STRATEGIES[strategy](train, test, 1), strict=True
    ):
        assert not after.isna().any().any()
        assert after.columns.tolist() == before.columns.tolist()
        seen = before["Hb"].notna()
        np.testing.assert_allclose(
            after.loc[seen[seen].index, "Hb"], before.loc[seen, "Hb"], rtol=1e-5
        )


def test_simple_imputation_uses_training_median(prepared):
    train, test = prepared
    _, filled = imputation.simple_imputation(train, test)
    gaps = test["Hb"].isna()
    assert (filled.loc[gaps, "Hb"] == train["Hb"].median()).all()


def test_knn_uses_other_patients_even_when_own_visits_are_closest():
    own = np.array([[1.0, np.nan], [1.0, 9.0], [1.0, 9.0]], dtype=np.float32)
    other = np.array([[2.0, 3.0], [2.0, 5.0]], dtype=np.float32)
    X = np.vstack([own, other])
    ids = np.array(["a", "a", "a", "b", "b"])
    assert imputation.knn_fill(X, X, ids, ids, (2,), 1)[2][0, 1] == 4.0


def test_evaluate_returns_metrics_for_each_model(prepared):
    train, test = imputation.simple_imputation(*prepared)
    metrics, curves = modeling.evaluate(train, test, "simple", 1)
    assert len(metrics) == 3
    assert metrics["Test_AUC"].between(0, 1).all()
    assert set(curves["Model"]) == set(metrics["Model"])


def test_lab_history_only_looks_back(registry):
    df = registry[[ID, DATE, TARGET, "Hb"]]
    history = features.add_lab_history(df, ["Hb"])
    cut = df[DATE] < df[DATE].iloc[8]
    past_only = features.add_lab_history(df[cut], ["Hb"])
    pd.testing.assert_frame_equal(history[cut], past_only)


def test_one_record_per_quarter(registry):
    doubled = pd.concat([registry, registry], ignore_index=True)
    assert len(features.last_record_per_quarter(doubled)) == len(registry)


def test_clinical_rules_fill_only_within_the_patient():
    df = pd.DataFrame(
        {
            ID: ["a", "a", "a", "b"],
            DATE: pd.to_datetime(["2000", "2001", "2002", "2000"]),
            "Genotype": [np.nan, 3.0, np.nan, np.nan],
            "Weight": [np.nan, 50.0, np.nan, np.nan],
            "Hb": [np.nan, 10.0, np.nan, np.nan],
        }
    )
    filled = clinical_rules.apply_clinical_rules(df)
    np.testing.assert_array_equal(filled["Genotype"], [3, 3, 3, np.nan])
    np.testing.assert_array_equal(filled["Weight"], [np.nan, 50, 50, np.nan])
    np.testing.assert_array_equal(filled["Hb"], df["Hb"])
