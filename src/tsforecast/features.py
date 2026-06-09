"""Конфигурация признаков для mlforecast и сборка объекта MLForecast."""
from __future__ import annotations


def feature_config(season: int = 24, weekly: int = 168) -> dict:
    """Единая конфигурация признаков ВР: лаги, скользящие статистики, календарь."""
    from mlforecast.lag_transforms import RollingMean, RollingStd

    return {
        "lags": [1, season, weekly],
        "lag_transforms": {
            season: [RollingMean(window_size=season), RollingStd(window_size=season)],
            weekly: [RollingMean(window_size=weekly)],
        },
        "date_features": ["hour", "dayofweek", "month"],
    }


def make_mlforecast(models: list, freq: str = "h", season: int = 24, weekly: int = 168) -> "MLForecast":
    """Собрать MLForecast с признаками ВР для глобального обучения по панели."""
    from mlforecast import MLForecast

    cfg = feature_config(season, weekly)
    return MLForecast(
        models=models,
        freq=freq,
        lags=cfg["lags"],
        lag_transforms=cfg["lag_transforms"],
        date_features=cfg["date_features"],
    )
