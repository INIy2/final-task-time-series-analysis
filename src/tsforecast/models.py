"""Реестры моделей по семействам: baseline, статистические, ML, DL."""
from __future__ import annotations


def baseline_models() -> list:
    from statsforecast.models import SeasonalNaive, HistoricAverage
    return [SeasonalNaive(season_length=24), HistoricAverage()]


def statistical_models(season_length: int = 24) -> list:
    """5 статистических методов statsforecast: авто и ручной режимы."""
    from statsforecast.models import AutoARIMA, ARIMA, AutoETS, AutoTheta, MSTL

    return [
        # approximation=True: оценка по CSS на этапе перебора моделей вместо полного MLE.
        # На почасовых рядах (m=24) ускоряет AutoARIMA ~в 19 раз (177с → 9с на ряд/окно),
        # не сужая пространство поиска. Спека прямо требует ограничивать стоимость
        # сезонного бэктеста на почасовых данных (раздел 9).
        AutoARIMA(season_length=season_length, approximation=True),   # авто
        ARIMA(order=(2, 0, 1), seasonal_order=(1, 1, 1),              # ручной (по ACF/PACF)
              season_length=season_length, alias="ARIMA_manual"),
        AutoETS(season_length=season_length),                         # авто
        AutoTheta(season_length=season_length),                       # авто
        MSTL(season_length=[season_length, season_length * 7], alias="MSTL"),  # ручной, двойная сезонность (суточная + недельная)
    ]


def ml_models() -> dict:
    """3 ML-модели для глобального обучения через mlforecast."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from sklearn.ensemble import RandomForestRegressor

    # random_state фиксирован: RF/XGB/LGBM стохастичны (bootstrap/сэмплинг),
    # без сида метрики (включая лучшую модель) «плывут» между прогонами —
    # для воспроизводимости отчёта это недопустимо.
    return {
        "LGBM": LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=64,
                              random_state=42, verbosity=-1),
        "XGB": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                            random_state=42, verbosity=0),
        "RF": RandomForestRegressor(n_estimators=200, max_depth=12,
                                    random_state=42, n_jobs=-1),
    }


def dl_models(h: int = 24, fast: bool = False) -> list:
    """3 DL-модели neuralforecast. fast=True — короткое обучение для локальной отладки."""
    from neuralforecast.models import NHITS, NBEATS, TFT

    max_steps = 50 if fast else 500
    input_size = 2 * 168  # две недели контекста
    return [
        NHITS(h=h, input_size=input_size, max_steps=max_steps),
        NBEATS(h=h, input_size=input_size, max_steps=max_steps),
        TFT(h=h, input_size=input_size, max_steps=max_steps),
    ]
