"""Train on the balanced sample, score the holdout, and save everything the README needs."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from churn import campaign, evaluate, model, page
from churn.data import NOT_FEATURES, load

SCORES = Path("output/scores.csv")
RESULTS = Path("docs/results.json")
POPULATION_RATE = 0.02  # monthly churn quoted in the case study, known before any scoring
KEEP = ["customer", "churn", "months", "eqpdays", "mou", "revenue"]


def run() -> dict:
    train, holdout = load()
    x, x_new = (df.drop(columns=NOT_FEATURES) for df in (train, holdout))

    aucs = model.compare(x, train["churn"])
    winner = aucs.idxmax()
    fitted = model.candidates()[winner].fit(x, train["churn"])
    raw_score = fitted.predict_proba(x_new)[:, 1]
    risk = model.to_population_rate(raw_score, POPULATION_RATE)

    scores = holdout[KEEP].assign(risk=risk)
    # A few bills are missing, and a few are credits.
    bill = scores["revenue"]
    scores["revenue"] = bill.fillna(bill.median()).clip(lower=0)
    SCORES.parent.mkdir(exist_ok=True)
    scores.to_csv(SCORES, index=False)
    page.build(scores)

    results = summarize(scores) | {"model": winner, "cross_validated_auc": aucs.to_dict()}
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    return results


def summarize(scores: pd.DataFrame) -> dict:
    """How good the scores are, and what each calling plan would earn."""
    churned, risk = scores["churn"], scores["risk"]
    churners = evaluate.by_risk_group(scores)["churners"]
    everyone = campaign.outcome(scores, page.DEFAULT_OFFER)
    return {
        "customers": len(scores),
        "holdout_auc": roc_auc_score(churned, risk),
        "holdout_churn": churned.mean(),
        "predicted_churn": risk.mean(),
        "lift_top_10pct": evaluate.lift(churned, risk),
        "lift_oldest_phones": evaluate.lift(churned, scores["eqpdays"].fillna(0)),
        "churners_in_top_10pct": churners[1] / churners.sum(),
        "plan_everyone": everyone.sum(),
        "plan_keeps_20pct": asdict(campaign.compare_rankings(scores, page.DEFAULT_OFFER)),
        "plan_keeps_10pct": asdict(campaign.compare_rankings(scores, page.WEAK_OFFER)),
    }
