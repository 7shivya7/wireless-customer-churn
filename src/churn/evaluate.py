"""How well a ranking finds churners."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Lift:
    """Churn rate in the riskiest slice, as a multiple of the overall rate."""

    value: float
    low: float
    high: float


def _lift(churned: np.ndarray, score: np.ndarray, share: float) -> float:
    size = round(len(score) * share)
    riskiest = np.argpartition(-score, size - 1)[:size]
    return churned[riskiest].mean() / churned.mean()


def lift(churned, score, share: float = 0.1, rounds: int = 1000, seed: int = 0) -> Lift:
    """Lift with a 95% bootstrap interval, resampling customers."""
    churned, score = np.asarray(churned), np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    resamples = (rng.integers(0, len(score), len(score)) for _ in range(rounds))
    low, high = np.percentile([_lift(churned[i], score[i], share) for i in resamples], [2.5, 97.5])
    return Lift(_lift(churned, score, share), low, high)


def by_risk_group(churned, risk, groups: int = 10) -> pd.DataFrame:
    """Predicted against actual churn. Group 1 holds the highest scores."""
    d = pd.DataFrame({"churned": np.asarray(churned), "risk": np.asarray(risk)})
    d = d.sort_values("risk", ascending=False, ignore_index=True)
    d["group"] = d.index * groups // len(d) + 1
    table = d.groupby("group").agg(
        customers=("churned", "size"),
        churners=("churned", "sum"),
        actual=("churned", "mean"),
        predicted=("risk", "mean"),
    )
    return table.assign(
        lift=table["actual"] / d["churned"].mean(),
        churners_found=table["churners"].cumsum() / table["churners"].sum(),
    )
