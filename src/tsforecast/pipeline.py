"""Сквозной конфигурируемый пайплайн прогноза ВР + замер производительности."""
from __future__ import annotations
from dataclasses import dataclass
import re
import time
import pandas as pd
from tsforecast import data, models, backtest, metrics

# Интервальные колонки Nixtla: "{model}-lo-{level}" / "{model}-hi-{level}".
# Якорим на суффикс (-lo-/-hi- + уровень), чтобы не отбросить легитимную
# колонку модели, в имени которой случайно есть подстрока "-lo-"/"-hi-".
_INTERVAL_COL = re.compile(r"-(lo|hi)-\d+$")


@dataclass
class PipelineConfig:
    data_path: str
    h: int = 24
    n_windows: int = 5
    freq: str = "h"
    levels: tuple[int, ...] = (80, 95)
    families: tuple[str, ...] = ("baseline", "stat", "ml", "dl")
    fast_dl: bool = False
    seasonality: int = 24


def _run_family(name: str, df, cfg: PipelineConfig):
    """Запустить бэктест одного семейства; вернуть (cv_df, секунды)."""
    t0 = time.perf_counter()
    if name == "baseline":
        cv = backtest.backtest_statsforecast(df, models.baseline_models(), cfg.h, cfg.n_windows, cfg.freq, cfg.levels)
    elif name == "stat":
        cv = backtest.backtest_statsforecast(df, models.statistical_models(cfg.seasonality), cfg.h, cfg.n_windows, cfg.freq, cfg.levels)
    elif name == "ml":
        cv = backtest.backtest_mlforecast(df, models.ml_models(), cfg.h, cfg.n_windows, cfg.freq, cfg.levels)
    elif name == "dl":
        cv = backtest.backtest_neuralforecast(df, models.dl_models(cfg.h, cfg.fast_dl), cfg.h, cfg.n_windows, cfg.freq, cfg.levels)
    else:
        raise ValueError(name)
    return cv, time.perf_counter() - t0


def run_pipeline(cfg: PipelineConfig) -> dict:
    df = data.load_prepared(cfg.data_path)
    frames, timings = [], []
    for fam in cfg.families:
        # Изолируем падение одного семейства: на Windows DL-стек (neuralforecast/
        # torch, нативная coreforecast DLL) может крашиться — не теряем из-за
        # этого уже посчитанные baseline/stat/ml. Падение фиксируем в timings.
        t0 = time.perf_counter()
        try:
            cv, secs = _run_family(fam, df, cfg)
            frames.append(cv)
            timings.append({"family": fam, "seconds": secs, "ok": True, "error": ""})
        except Exception as e:  # noqa: BLE001 — исследовательский прогон, любое падение семейства не должно ронять остальные
            timings.append({"family": fam, "seconds": time.perf_counter() - t0,
                            "ok": False, "error": f"{type(e).__name__}: {e}"})
    if not frames:
        failed = "; ".join(f"{t['family']}: {t['error']}" for t in timings)
        raise RuntimeError(f"Ни одно семейство не отработало: {failed}")
    cv_all = backtest.merge_cv_results(frames)
    model_cols = [c for c in cv_all.columns
                  if c not in backtest.KEYS and not _INTERVAL_COL.search(c)]
    met = metrics.point_metrics(cv_all, models=model_cols, seasonality=cfg.seasonality)
    return {
        "cv_results": cv_all,
        "metrics": met,
        "timings": pd.DataFrame(timings),
        "model_cols": model_cols,
    }
