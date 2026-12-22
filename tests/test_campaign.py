import numpy as np
import pandas as pd
import pytest

from churn.campaign import Offer, compare_rankings, interval, outcome, plan


@pytest.fixture
def scored():
    return pd.DataFrame(
        {
            "customer": [1, 2, 3],
            "risk": [0.10, 0.01, 0.05],
            "revenue": [50.0, 50.0, 50.0],
            "churn": [1, 0, 0],
        }
    )


OFFER = Offer(cost=5, save_rate=0.5, margin=0.5, months_kept=12)  # one save is worth $300


def test_plan_contacts_only_customers_who_pay_for_themselves(scored):
    result = plan(scored, OFFER)
    assert result.customers["customer"].tolist() == [1, 3]
    assert result.expected_profit == pytest.approx((15 - 5) + (7.5 - 5))


def test_plan_stops_at_the_top_of_the_profit_curve(scored):
    result = plan(scored, OFFER)
    assert result.profit_curve["profit"].max() == pytest.approx(result.expected_profit)


def test_expensive_offer_contacts_nobody(scored):
    assert plan(scored, Offer(cost=500, save_rate=0.5)).contacts == 0


def test_outcome_uses_who_really_left(scored):
    assert outcome(plan(scored, OFFER).customers, OFFER).sum() == pytest.approx(150 - 2 * 5)


def test_a_big_bill_can_outrank_a_higher_risk():
    scored = pd.DataFrame(
        {"customer": [1, 2], "risk": [0.06, 0.05], "revenue": [10.0, 200.0], "churn": [1, 1]}
    )
    offer = Offer(cost=5, save_rate=0.5, margin=0.5, months_kept=12)
    result = compare_rankings(scored, offer)
    assert result.contacts == 1
    assert result.by_value > result.by_risk


def test_interval_surrounds_the_total():
    profits = np.random.default_rng(0).normal(1, 5, 500)
    low, high = interval(profits)
    assert low < profits.sum() < high
