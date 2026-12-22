"""Turn churn risk into a campaign: who to contact, and whether it pays."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Offer:
    """What the business has to assume. None of this can be read from the data."""

    cost: float  # per customer contacted
    save_rate: float  # share of would-be churners the offer keeps
    margin: float = 0.4  # profit share of the monthly bill
    months_kept: int = 12  # how long a saved customer stays

    def value_of_a_save(self, monthly_bill):
        return monthly_bill * self.margin * self.months_kept

    def expected_profit(self, risk, monthly_bill):
        """Per customer contacted. Most would have stayed anyway, but they still cost money."""
        return risk * self.save_rate * self.value_of_a_save(monthly_bill) - self.cost


@dataclass(frozen=True)
class Plan:
    contacts: int
    expected_profit: float
    profit_curve: pd.DataFrame
    customers: pd.DataFrame


def with_bill(scored: pd.DataFrame) -> pd.DataFrame:
    """Fill the few missing bills with the median, and treat credits as zero."""
    bill = scored["revenue"].fillna(scored["revenue"].median()).clip(lower=0)
    return scored.assign(revenue=bill)


def plan(scored: pd.DataFrame, offer: Offer) -> Plan:
    """Contact everyone whose expected profit is above zero, best first.

    `scored` needs the columns customer, risk and revenue.
    """
    scored = with_bill(scored)
    ranked = scored.assign(expected_profit=offer.expected_profit(scored["risk"], scored["revenue"]))
    ranked = ranked.sort_values("expected_profit", ascending=False, ignore_index=True)
    curve = pd.DataFrame(
        {"contacts": np.arange(1, len(ranked) + 1), "profit": ranked["expected_profit"].cumsum()}
    )
    worth_it = ranked[ranked["expected_profit"] > 0]
    return Plan(len(worth_it), worth_it["expected_profit"].sum(), curve, worth_it)


def outcome(customers: pd.DataFrame, offer: Offer) -> np.ndarray:
    """Profit from each contacted customer, using who really left instead of predicted risk."""
    return offer.expected_profit(customers["churn"], customers["revenue"]).to_numpy()


def interval(profits: np.ndarray, rounds: int = 20_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap range for a campaign's total. Few customers leave, so luck matters.

    Everyone who stays costs the same, so there are few distinct profits. Drawing how often
    each one turns up gives the same answer as drawing customers one by one, only faster.
    """
    values, counts = np.unique(profits, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(profits), counts / len(profits), rounds)
    totals = draws @ values
    low, high = np.percentile(totals, [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class RankingComparison:
    """The same number of calls, chosen two ways, scored on who really left."""

    contacts: int
    by_value: float
    by_value_range: tuple[float, float]
    by_risk: float
    gain_range: tuple[float, float]


def compare_rankings(scored: pd.DataFrame, offer: Offer) -> RankingComparison:
    """Does weighing risk by the bill beat calling the riskiest customers?

    The gain is resampled over all customers, with both lists marked on the same rows, so
    customers on both lists cancel out.
    """
    scored = with_bill(scored)
    contacts = plan(scored, offer).contacts
    profits = outcome(scored, offer)

    def listed(score: pd.Series) -> np.ndarray:
        return score.rank(ascending=False, method="first").le(contacts).to_numpy()

    by_value, by_risk = listed(scored["risk"] * scored["revenue"]), listed(scored["risk"])
    gain = profits * (by_value.astype(int) - by_risk.astype(int))
    return RankingComparison(
        contacts=contacts,
        by_value=float(profits[by_value].sum()),
        by_value_range=interval(profits[by_value]),
        by_risk=float(profits[by_risk].sum()),
        gain_range=interval(gain),
    )
