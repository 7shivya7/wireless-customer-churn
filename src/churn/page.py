"""Build docs/index.html, a page that explains the result and lets anyone change the offer.

The page holds running totals for every 50 customers, never individual customers. That is
enough, because profit for the first n calls is

    save_rate * margin * months * (bills at risk among those n) - cost * n
"""

import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Template

from churn.campaign import Offer, compare_rankings, with_bill
from churn.evaluate import by_risk_group

STEP = 50
DEFAULT_OFFER = Offer(cost=3.0, save_rate=0.2)


def _running_totals(scored: pd.DataFrame, order: pd.Series) -> dict[str, list[float]]:
    """Bills at risk (predicted) and bills lost (what happened), adding up in contact order."""
    ranked = scored.loc[order.sort_values(ascending=False, kind="stable").index]
    stops = np.append(np.arange(STEP, len(ranked), STEP), len(ranked)) - 1
    predicted = (ranked["risk"] * ranked["revenue"]).cumsum().iloc[stops]
    actual = (ranked["churn"] * ranked["revenue"]).cumsum().iloc[stops]
    return {"predicted": predicted.round(1).tolist(), "actual": actual.round(1).tolist()}


def build(scores: pd.DataFrame, path: Path) -> None:
    scored = with_bill(scores)
    groups = by_risk_group(scored["churn"], scored["risk"])
    tenure = scored[scored["months"].between(6, 30)].groupby("months")["churn"].mean()
    payload = {
        "step": STEP,
        "customers": len(scored),
        "average": scored["churn"].mean(),
        "value": _running_totals(scored, scored["risk"] * scored["revenue"]),
        "risk": _running_totals(scored, scored["risk"]),
        "groups": groups[["predicted", "actual"]].round(4).to_dict("list"),
        "tenure": {"months": tenure.index.tolist(), "churn": tenure.round(4).tolist()},
    }
    template = Template(files("churn").joinpath("templates/page.html").read_text("utf-8"))
    html = template.render(
        payload=json.dumps(payload, separators=(",", ":")),
        result=compare_rankings(scores, DEFAULT_OFFER),
        customers=len(scored),
    )
    path.write_text(html, encoding="utf-8")
