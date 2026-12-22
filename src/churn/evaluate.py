"""How well a ranking finds churners."""

import numpy as np
import pandas as pd


def _lift(churned: np.ndarray, score: np.ndarray, share: float) -> float:
    size = round(len(score) * share)
    riskiest = np.argpartition(-score, size - 1)[:size]
    return churned[riskiest].mean() / churned.mean()


def lift(churned: pd.Series, score, share: float = 0.1, rounds: int = 1000) -> dict[str, float]:
    """Churn in the riskiest slice as a multiple of average, with a 95% bootstrap range."""
    churned, score = np.asarray(churned), np.asarray(score, dtype=float)
    rng = np.random.default_rng(0)
    resamples = (rng.integers(0, len(score), len(score)) for _ in range(rounds))
    low, high = np.percentile([_lift(churned[i], score[i], share) for i in resamples], [2.5, 97.5])
    return {"value": _lift(churned, score, share), "low": low, "high": high}


def by_risk_group(scored: pd.DataFrame, groups: int = 10) -> pd.DataFrame:
    """Predicted against actual churn. Group 1 holds the highest scores."""
    ranked = scored.sort_values("risk", ascending=False, ignore_index=True)
    group = ranked.index * groups // len(ranked) + 1
    return ranked.groupby(group).agg(
        churners=("churn", "sum"), actual=("churn", "mean"), predicted=("risk", "mean")
    )
