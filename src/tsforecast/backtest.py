"""Единый интерфейс скользящего бэктеста (cross_validation) по семействам моделей."""
from __future__ import annotations
import pandas as pd

KEYS = ["unique_id", "ds", "cutoff", "y"]


def merge_cv_results(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Слить CV-результаты разных семейств по структурным ключам.

    Мёрж по ["unique_id","ds","cutoff"] (НЕ по y, чтобы float-расхождения y
    не отбрасывали строки); y берётся из первого кадра. Дубли колонок моделей
    между семействами — ошибка (иначе pandas молча переименует в _x/_y).
    """
    if not frames:
        raise ValueError("merge_cv_results требует хотя бы один DataFrame")
    merge_keys = ["unique_id", "ds", "cutoff"]
    out = frames[0]
    for f in frames[1:]:
        new_cols = [c for c in f.columns if c not in KEYS]
        overlap = set(new_cols) & set(out.columns)
        if overlap:
            raise ValueError(f"Дублирующиеся колонки моделей между семействами: {sorted(overlap)}")
        out = out.merge(f[merge_keys + new_cols], on=merge_keys, how="inner")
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
    return cv.reset_index() if "unique_id" not in cv.columns else cv


def backtest_neuralforecast(df, models, h, n_windows, freq="h", level=(80, 95)) -> pd.DataFrame:
    from neuralforecast import NeuralForecast

    nf = NeuralForecast(models=models, freq=freq)
    cv = nf.cross_validation(df=df, n_windows=n_windows, step_size=h)
    return cv.reset_index() if "unique_id" not in cv.columns else cv


def backtest_prophet(df, h, n_windows, freq="h", level=(80, 95)) -> pd.DataFrame:
    """Бэктест Prophet по каждому ряду; столбцы Prophet + интервалы на каждый уровень."""
    from prophet import Prophet

    rows = []
    for uid, g in df.groupby("unique_id"):
        g = g.sort_values("ds")
        if len(g) <= n_windows * h:
            raise ValueError(
                f"Ряд '{uid}': {len(g)} точек недостаточно для {n_windows} окон по h={h}"
            )
        for w in range(n_windows, 0, -1):
            cutoff_idx = len(g) - w * h
            train = g.iloc[:cutoff_idx][["ds", "y"]]
            test = g.iloc[cutoff_idx:cutoff_idx + h]
            block = {
                "unique_id": uid, "ds": test["ds"].values,
                "cutoff": train["ds"].iloc[-1], "y": test["y"].values,
            }
            point_done = False
            for lv in level:
                m = Prophet(weekly_seasonality=True, daily_seasonality=True,
                            interval_width=lv / 100)
                m.fit(train)
                fut = m.make_future_dataframe(periods=h, freq=freq, include_history=False)
                pred = m.predict(fut)
                if not point_done:
                    block["Prophet"] = pred["yhat"].values
                    point_done = True
                block[f"Prophet-lo-{lv}"] = pred["yhat_lower"].values
                block[f"Prophet-hi-{lv}"] = pred["yhat_upper"].values
            rows.append(pd.DataFrame(block))
    return pd.concat(rows, ignore_index=True)
