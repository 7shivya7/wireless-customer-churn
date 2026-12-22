import numpy as np
import pandas as pd
import pytest

from churn import evaluate, model


def test_population_rate_maps_an_average_score_to_the_real_rate():
    assert model.to_population_rate(np.array([0.5]), 0.02) == pytest.approx([0.02])


def test_population_rate_keeps_the_ranking():
    p = np.linspace(0.01, 0.99, 50)
    assert (np.diff(model.to_population_rate(p, 0.02)) > 0).all()


def test_perfect_ranking_reaches_the_maximum_lift():
    churned = np.repeat([1, 0], [10, 90])
    result = evaluate.lift(churned, np.linspace(1, 0, 100), rounds=50)
    assert result["value"] == pytest.approx(10)


def test_risk_groups_cover_every_churner_once():
    rng = np.random.default_rng(1)
    scored = pd.DataFrame({"churn": rng.integers(0, 2, 1003), "risk": rng.random(1003)})
    table = evaluate.by_risk_group(scored)
    assert len(table) == 10
    assert table["churners"].sum() == scored["churn"].sum()
