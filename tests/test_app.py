"""Open the planner app on made-up customers and make sure it runs."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent


def test_app_opens_and_reacts_to_a_costlier_offer(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 500
    scores = pd.DataFrame(
        {
            "customer": np.arange(n),
            "churn": rng.integers(0, 2, n),
            "months": rng.integers(6, 40, n),
            "eqpdays": rng.integers(0, 900, n),
            "mou": rng.gamma(2, 200, n),
            "retcalls": 0,
            "revenue": rng.gamma(2, 30, n),
            "risk": rng.uniform(0, 0.1, n),
        }
    )
    (tmp_path / "output").mkdir()
    scores.to_csv(tmp_path / "output" / "scores.csv", index=False)
    shutil.copy(ROOT / "docs" / "results.json", tmp_path / "output" / "metrics.json")
    monkeypatch.chdir(tmp_path)

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    before = app.title[0].value
    app.slider[0].set_value(app.slider[0].max).run()
    assert not app.exception
    assert app.title[0].value != before
