"""Метрики качества прогноза: точечные, интервальные, статистические тесты."""
from __future__ import annotations
import functools
import numpy as np
import pandas as pd
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, rmse, mape, smape, mase


def point_metrics(cv_df: pd.DataFrame, models: list[str], seasonality: int = 24) -> pd.DataFrame:
    """Таблица точечных метрик (mae, rmse, mape, smape) по рядам и моделям.

    MASE требует обучающую историю — считается отдельно через `mase_metrics`.
    """
    res = evaluate(cv_df, metrics=[mae, rmse, mape, smape], models=models)
    return res


def mase_metrics(cv_df: pd.DataFrame, train_df: pd.DataFrame, models: list[str],
                 seasonality: int = 24) -> pd.DataFrame:
    """Масштабонезависимая MASE; требует обучающую панель train_df для нормировки."""
    fn = functools.partial(mase, seasonality=seasonality)
    fn.__name__ = "mase"
    return evaluate(cv_df, metrics=[fn], models=models, train_df=train_df)


def coverage(cv_df: pd.DataFrame, model: str, level: int) -> float:
    """Доля фактов, попавших в интервал [lo, hi] заданного уровня."""
    lo, hi = cv_df[f"{model}-lo-{level}"], cv_df[f"{model}-hi-{level}"]
    inside = (cv_df["y"] >= lo) & (cv_df["y"] <= hi)
    return float(inside.mean())


def winkler_score(cv_df: pd.DataFrame, model: str, level: int) -> float:
    """Средний Winkler score интервала (меньше — лучше)."""
    if not 0 < level < 100:
        raise ValueError(f"level должен быть в диапазоне 1..99, получено {level}")
    alpha = 1 - level / 100
    lo, hi = cv_df[f"{model}-lo-{level}"].to_numpy(), cv_df[f"{model}-hi-{level}"].to_numpy()
    y = cv_df["y"].to_numpy()
    width = hi - lo
    below = y < lo
    above = y > hi
    score = width + below * (2 / alpha) * (lo - y) + above * (2 / alpha) * (y - hi)
    return float(np.mean(score))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int, power: int = 2) -> tuple[float, float]:
    """Тест Диболда–Мариано (с поправкой Харви) равной точности двух прогнозов.

    Возвращает (статистика, p-value двустороннего теста). e1, e2 — ошибки моделей.
    """
    from scipy.stats import t as student_t

    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if e1.shape != e2.shape:
        raise ValueError("e1 и e2 должны быть одной длины")
    if h < 1:
        raise ValueError("h должно быть >= 1")
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    if n <= h:
        raise ValueError(f"нужно как минимум {h + 1} наблюдений для h={h}, получено {n}")
    d_bar = d.mean()
    # длиннопериодная дисперсия с учётом автокорреляции до лага h-1
    # (gamma[0] — выборочная дисперсия с ddof=1 для согласованности с np.cov)
    gamma = [np.cov(d[k:], d[:-k])[0, 1] if k else d.var(ddof=1) for k in range(h)]
    var_d = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var_d <= 0:
        raise ValueError(
            "оценка длиннопериодной дисперсии не положительна "
            f"(var_d={var_d:.3g}); тест ДМ неприменим на этих данных"
        )
    dm = d_bar / np.sqrt(var_d)
    # поправка Харви на малую выборку
    harvey = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= harvey
    p = 2 * student_t.cdf(-abs(dm), df=n - 1)
    return float(dm), float(p)
