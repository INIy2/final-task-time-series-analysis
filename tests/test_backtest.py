import pandas as pd
from tsforecast import backtest, models


def test_merge_cv_results_keeps_keys():
    base = pd.DataFrame({"unique_id": ["A"], "ds": pd.to_datetime(["2020-01-01"]),
                         "cutoff": pd.to_datetime(["2019-12-31"]), "y": [1.0]})
    a = base.assign(M1=1.1)
    b = base.assign(M2=1.2)
    merged = backtest.merge_cv_results([a, b])
    assert {"M1", "M2", "y"} <= set(merged.columns)
    assert len(merged) == 1


def test_backtest_statsforecast_smoke(toy_panel):
    cv = backtest.backtest_statsforecast(
        toy_panel, models=models.baseline_models(), h=24, n_windows=2, level=[80, 95])
    assert {"unique_id", "ds", "cutoff", "y"} <= set(cv.columns)
    assert any(c.startswith("SeasonalNaive") for c in cv.columns)
    assert "SeasonalNaive-lo-80" in cv.columns
    assert "SeasonalNaive-hi-95" in cv.columns
