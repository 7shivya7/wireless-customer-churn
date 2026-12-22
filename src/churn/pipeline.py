"""Train on the balanced sample, score the holdout, save what the app and README need."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from churn import charts, evaluate, model, page
from churn.data import DATA_PATH, TARGET, load

OUTPUT = Path("output")
SCORES = OUTPUT / "scores.csv"
METRICS = OUTPUT / "metrics.json"
POPULATION_RATE = 0.02  # monthly churn quoted in the case study, known before any scoring
KEEP = ["customer", "churn", "months", "eqpdays", "mou", "retcalls", "revenue"]


def run(data_path: Path = DATA_PATH, docs: Path = Path("docs")) -> dict:
    data = load(data_path)
    x, y = data.train[data.features], data.train[TARGET]
    x_new, y_new = data.holdout[data.features], data.holdout[TARGET]

    comparison = model.compare(x, y)
    winner = comparison.index[0]
    fitted = model.fit(winner, x, y)
    raw_score = fitted.predict_proba(x_new)[:, 1]
    risk = model.to_population_rate(raw_score, POPULATION_RATE)
    groups = evaluate.by_risk_group(y_new, risk)
    importance = permutation_importance(
        fitted, x_new, y_new, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1
    )
    metrics = {
        "model": winner,
        "cross_validated_auc": comparison["mean"].round(4).to_dict(),
        "holdout_auc": round(roc_auc_score(y_new, risk), 4),
        "holdout_churn": y_new.mean(),
        "predicted_churn": risk.mean(),
        "lift_top_10pct": asdict(evaluate.lift(y_new, risk)),
        "lift_oldest_phones": asdict(evaluate.lift(y_new, x_new["eqpdays"].fillna(0))),
        "churners_in_top_10pct": groups.loc[1, "churners_found"],
        "top_features": pd.Series(importance.importances_mean, index=x_new.columns)
        .nlargest(6).round(4).to_dict(),
    }  # fmt: skip

    OUTPUT.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)
    scores = data.holdout[KEEP].assign(risk=risk)
    scores.to_csv(SCORES, index=False)
    page.build(scores, docs / "index.html")
    METRICS.write_text(json.dumps(metrics, indent=2))
    charts.anniversary(data.holdout, docs / "anniversary.png")
    charts.predicted_vs_actual(groups, docs / "predicted_vs_actual.png")
    return metrics
