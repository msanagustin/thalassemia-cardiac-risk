"""Training and evaluation of the classifiers."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import CV_FOLDS, ID, SEED, TARGET
from .imputation import predictors


def make_models(y_train: pd.Series, handles_nan_only: bool, n_jobs: int = -1) -> dict:
    """Classifiers to compare. With NaNs in the data only XGBoost is usable."""
    negatives, positives = np.bincount(y_train)
    models = {}
    if not handles_nan_only:
        models["Logistic Regression"] = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        )
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=SEED, n_jobs=n_jobs
        )
    models["XGBoost"] = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        scale_pos_weight=negatives / positives,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=n_jobs,
    )
    return models


def evaluate(train: pd.DataFrame, test: pd.DataFrame, strategy: str, n_jobs: int = -1):
    """Cross-validate on train, refit, and score the untouched test patients.

    Returns the metrics table and the ROC curve points of each model.
    """
    cols = predictors(train)
    X_train, y_train = train[cols], train[TARGET]
    X_test, y_test = test[cols], test[TARGET]
    folds = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    rows, curves = [], []
    for name, model in make_models(y_train, strategy == "none", n_jobs).items():
        cv = cross_val_score(
            clone(model), X_train, y_train, groups=train[ID], cv=folds, scoring="roc_auc"
        )
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append(
            {
                "Imputation": strategy,
                "Model": name,
                "CV_AUC_mean": cv.mean(),
                "CV_AUC_std": cv.std(),
                "Test_AUC": roc_auc_score(y_test, prob),
                "Test_AP": average_precision_score(y_test, prob),
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1_score(y_test, pred, zero_division=0),
            }
        )
        print(f"{strategy} | {name}: CV AUC {cv.mean():.3f}, test AUC {rows[-1]['Test_AUC']:.3f}")
        fpr, tpr, _ = roc_curve(y_test, prob)
        curves.append(pd.DataFrame({"Model": name, "fpr": fpr, "tpr": tpr}))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)
