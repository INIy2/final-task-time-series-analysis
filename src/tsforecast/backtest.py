"""Единый интерфейс скользящего бэктеста (cross_validation) по семействам моделей."""
from __future__ import annotations
import pandas as pd

KEYS = ["unique_id", "ds", "cutoff", "y"]


def merge_cv_results(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Слить CV-результаты разных семейств по общим ключам."""
    out = frames[0]
    for f in frames[1:]:
        new_cols = [c for c in f.columns if c not in KEYS]
        out = out.merge(f[KEYS + new_cols], on=KEYS, how="inner")
    return out


def backtest_statsforecast(df, models, h, n_windows, freq="h", level=(80, 95)) -> pd.DataFrame:
    from statsforecast import StatsForecast

    sf = StatsForecast(models=models, freq=freq, n_jobs=-1)
    cv = sf.cross_validation(df=df, h=h, n_windows=n_windows, step_size=h, level=list(level))
    return cv.reset_index() if "unique_id" not in cv.columns else cv


def backtest_mlforecast(df, models, h, n_windows, freq="h", level=(80, 95)) -> pd.DataFrame:
    from mlforecast.utils import PredictionIntervals
    from tsforecast.features import make_mlforecast

    fcst = make_mlforecast(models, freq=freq)
    cv = fcst.cross_validation(
        df=df, h=h, n_windows=n_windows, step_size=h,
        prediction_intervals=PredictionIntervals(n_windows=2, h=h),
        level=list(level),
    )
    return cv


def backtest_neuralforecast(df, models, h, n_windows, freq="h", level=(80, 95)) -> pd.DataFrame:
    from neuralforecast import NeuralForecast

    nf = NeuralForecast(models=models, freq=freq)
    cv = nf.cross_validation(df=df, n_windows=n_windows, step_size=h)
    return cv.reset_index() if "unique_id" not in cv.columns else cv


def backtest_prophet(df, h, n_windows, freq="h") -> pd.DataFrame:
    """Бэктест Prophet по каждому ряду; возвращает CV-кадр со столбцом 'Prophet'."""
    from prophet import Prophet

    rows = []
    for uid, g in df.groupby("unique_id"):
        g = g.sort_values("ds")
        for w in range(n_windows, 0, -1):
            cutoff_idx = len(g) - w * h
            train = g.iloc[:cutoff_idx][["ds", "y"]]
            test = g.iloc[cutoff_idx:cutoff_idx + h]
            m = Prophet(weekly_seasonality=True, daily_seasonality=True)
            m.fit(train)
            fut = m.make_future_dataframe(periods=h, freq=freq, include_history=False)
            pred = m.predict(fut)
            rows.append(pd.DataFrame({
                "unique_id": uid, "ds": test["ds"].values, "cutoff": train["ds"].iloc[-1],
                "y": test["y"].values, "Prophet": pred["yhat"].values,
                "Prophet-lo-80": pred["yhat_lower"].values, "Prophet-hi-80": pred["yhat_upper"].values,
            }))
    return pd.concat(rows, ignore_index=True)
