import numpy as np
import pandas as pd
from tsforecast import metrics


def _cv_df():
    ds = pd.date_range("2020-02-01", periods=24, freq="h")
    y = np.linspace(100, 120, 24)
    return pd.DataFrame({
        "unique_id": "A", "ds": ds, "cutoff": ds[0], "y": y,
        "ModelX": y + 2.0,                      # постоянная ошибка +2
        "ModelX-lo-80": y - 5, "ModelX-hi-80": y + 9,
    })


def test_point_metrics_has_expected_models_and_metrics():
    res = metrics.point_metrics(_cv_df(), models=["ModelX"])
    assert set(res["metric"]) >= {"mae", "rmse", "mape", "smape"}
    mae = res.loc[res.metric == "mae", "ModelX"].iloc[0]
    assert abs(mae - 2.0) < 1e-6


def test_coverage_and_winkler_run():
    cv = _cv_df()
    cov = metrics.coverage(cv, "ModelX", level=80)
    assert 0.0 <= cov <= 1.0
    w = metrics.winkler_score(cv, "ModelX", level=80)
    assert w > 0
    assert abs(cov - 1.0) < 1e-9
    assert abs(w - 14.0) < 1e-9


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    e_good = rng.normal(0, 1, 200)
    e_bad = rng.normal(0, 3, 200)
    stat, p = metrics.diebold_mariano(e_good, e_bad, h=24)
    assert p < 0.05  # точность различается значимо


def test_diebold_mariano_one_step_horizon():
    rng = np.random.default_rng(0)
    e_good = rng.normal(0, 1, 200)
    e_bad = rng.normal(0, 3, 200)
    stat, p = metrics.diebold_mariano(e_good, e_bad, h=1)
    assert p < 0.05
