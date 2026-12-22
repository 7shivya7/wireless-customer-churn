"""Every headline number in the README has to match docs/results.json."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text("utf-8")
RESULTS = json.loads((ROOT / "docs" / "results.json").read_text("utf-8"))


def test_plan_table_matches_the_results():
    plans = RESULTS["plans"]
    main = plans["keeps_20_percent"]
    assert f"| {main['contacts']:,} | **${main['by_value']:,.0f}** |" in README
    assert f"| {main['contacts']:,} | ${main['by_risk']:,.0f} |" in README
    assert f"| {plans['customers']:,} | -${-plans['everyone']:,.0f} |" in README


def test_uncertain_gain_is_not_oversold():
    plans = RESULTS["plans"]
    assert plans["keeps_20_percent"]["gain_range"][0] > 0
    assert plans["keeps_10_percent"]["gain_range"][0] < 0
    assert "that gain is no longer certain" in README


def test_model_table_matches_the_results():
    lift = RESULTS["lift_top_10pct"]
    assert (
        f"**{lift['value']:.1f} times** (95% range {lift['low']:.1f} to {lift['high']:.1f})"
        in README
    )
    assert f"| {RESULTS['churners_in_top_10pct']:.0%} |" in README
    assert f"| {RESULTS['holdout_auc']:.2f} |" in README
