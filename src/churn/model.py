"""Feature engineering, model comparison and calibrated scoring."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer

SEED = 0
DAYS_PER_MONTH = 30.4


def add_features(x: pd.DataFrame) -> pd.DataFrame:
    """Ratios that put raw usage in context. Each uses one row only, so nothing can leak."""
    calls = x["outcalls"] + x["incalls"] + x["dropblk"]
    return x.assign(
        phone_age_vs_tenure=x["eqpdays"] / (x["months"] * DAYS_PER_MONTH),
        months_since_anniversary=x["months"] % 12,
        minutes_change_share=x["changem"] / (x["mou"] + 1),
        bill_change_share=x["changer"] / (x["revenue"] + 1),
        cost_per_minute=x["revenue"] / (x["mou"] + 1),
        failed_call_share=x["dropblk"] / (calls + 1),
        overage_share=x["overage"] / (x["mou"] + 1),
        idle_lines=x["uniqsubs"] - x["actvsubs"],
    )


def boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=700,
        max_leaf_nodes=12,
        max_features=0.3,
        min_samples_leaf=200,
        l2_regularization=5,
        random_state=SEED,
    )


def candidates() -> dict[str, BaseEstimator]:
    return {
        "Logistic regression": make_pipeline(
            FunctionTransformer(add_features),
            SimpleImputer(strategy="median", add_indicator=True),
            QuantileTransformer(random_state=SEED),
            LogisticRegression(max_iter=1000),
        ),
        "Boosting, raw columns": boosting(),
        "Boosting, added ratios": make_pipeline(FunctionTransformer(add_features), boosting()),
    }


def compare(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Five fold cross validation on the training sample only."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = {
        name: cross_val_score(model, x, y, cv=folds, scoring="roc_auc", n_jobs=-1)
        for name, model in candidates().items()
    }
    table = pd.DataFrame(aucs).agg(["mean", "std"]).T
    return table.sort_values("mean", ascending=False)


def fit(name: str, x: pd.DataFrame, y: pd.Series) -> BaseEstimator | Pipeline:
    return candidates()[name].fit(x, y)


def to_population_rate(p: np.ndarray, population: float, sample: float = 0.5) -> np.ndarray:
    """Undo the 50/50 training mix, so that a score of 0.05 means a 5% chance of leaving."""
    odds = p / (1 - p) * (population / (1 - population)) / (sample / (1 - sample))
    return odds / (1 + odds)
