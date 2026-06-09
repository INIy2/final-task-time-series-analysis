"""Визуализации: ряды, декомпозиция, ACF/PACF, прогнозы, остатки."""
from __future__ import annotations
import os

# ВАЖНО: на Windows DLL coreforecast падает, если statsforecast.models загружается
# уже после matplotlib. Поэтому statsforecast.models предварительно загружается здесь
# (кешируется в sys.modules) до любого импорта matplotlib.
# Этот импорт безопасен: он происходит на уровне модуля до первого plt-вызова.
try:
    import statsforecast.models as _sf_models_warmup  # noqa: F401  (preload, Windows DLL fix)
except Exception:
    pass  # без statsforecast — только plot_series/plot_forecast по DataFrame

# Задаём бэкенд Agg: тесты/CI/сервер — без дисплея.
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd


def _get_plt():
    """Ленивый импорт matplotlib.pyplot (вызывается уже после preload statsforecast)."""
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path: str | None):
    plt = _get_plt()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_series(df: pd.DataFrame, uid: str, path: str | None = None):
    plt = _get_plt()
    g = df[df.unique_id == uid].sort_values("ds")
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(g["ds"], g["y"], lw=0.6)
    ax.set_title(f"Электропотребление: {uid}")
    ax.set_xlabel("время"); ax.set_ylabel("MW")
    return _save(fig, path)


def plot_decomposition(df: pd.DataFrame, uid: str, periods=(24, 168), path: str | None = None):
    from statsmodels.tsa.seasonal import MSTL as SM_MSTL

    g = df[df.unique_id == uid].sort_values("ds").set_index("ds")["y"]
    res = SM_MSTL(g, periods=periods).fit()
    fig = res.plot(); fig.set_size_inches(12, 8)
    return _save(fig, path)


def plot_acf_pacf(df: pd.DataFrame, uid: str, lags: int = 72, path: str | None = None):
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    plt = _get_plt()

    g = df[df.unique_id == uid].sort_values("ds")["y"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    plot_acf(g, lags=lags, ax=axes[0]); plot_pacf(g, lags=lags, ax=axes[1])
    return _save(fig, path)


def plot_forecast(cv_df: pd.DataFrame, uid: str, model: str, level: int = 80, path: str | None = None):
    plt = _get_plt()
    g = cv_df[cv_df.unique_id == uid].sort_values("ds")
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(g["ds"], g["y"], label="факт", lw=1)
    ax.plot(g["ds"], g[model], label=model, lw=1)
    lo, hi = f"{model}-lo-{level}", f"{model}-hi-{level}"
    if lo in g and hi in g:
        ax.fill_between(g["ds"], g[lo], g[hi], alpha=0.2, label=f"{level}% интервал")
    ax.set_title(f"Прогноз {model}: {uid}"); ax.legend()
    return _save(fig, path)


def plot_residuals(cv_df: pd.DataFrame, uid: str, model: str, path: str | None = None):
    from statsmodels.graphics.tsaplots import plot_acf
    plt = _get_plt()

    g = cv_df[cv_df.unique_id == uid].sort_values("ds")
    resid = (g["y"] - g[model]).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    axes[0].plot(g["ds"], g["y"] - g[model], lw=0.6); axes[0].set_title(f"Остатки {model}: {uid}")
    plot_acf(resid, lags=48, ax=axes[1])
    return _save(fig, path)
