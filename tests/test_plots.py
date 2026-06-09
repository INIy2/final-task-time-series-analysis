import os
from tsforecast import plots, backtest, models


def test_plot_series_saves_png(tmp_path, toy_panel):
    p = tmp_path / "series.png"
    plots.plot_series(toy_panel, uid="A", path=str(p))
    assert os.path.exists(p) and os.path.getsize(p) > 0


def test_plot_forecast_saves_png(tmp_path, toy_panel):
    cv = backtest.backtest_statsforecast(toy_panel, models.baseline_models(), h=24, n_windows=1)
    p = tmp_path / "fcst.png"
    plots.plot_forecast(cv, uid="A", model="SeasonalNaive", path=str(p))
    assert os.path.exists(p)
