"""Подготовка и загрузка панели почасового электропотребления PJM."""
from __future__ import annotations
import pandas as pd

# Регион -> (имя файла в датасете Kaggle, имя колонки нагрузки)
REGIONS: dict[str, tuple[str, str]] = {
    "AEP": ("AEP_hourly.csv", "AEP_MW"),
    "COMED": ("COMED_hourly.csv", "COMED_MW"),
    "DAYTON": ("DAYTON_hourly.csv", "DAYTON_MW"),
    "DOM": ("DOM_hourly.csv", "DOM_MW"),
    "DUQ": ("DUQ_hourly.csv", "DUQ_MW"),
    "PJME": ("PJME_hourly.csv", "PJME_MW"),
}


def fill_time_gaps(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Привести каждый ряд к регулярной сетке и заполнить пропуски интерполяцией."""
    out = []
    for uid, g in df.groupby("unique_id", sort=False):
        g = g.sort_values("ds").drop_duplicates("ds")
        full = pd.date_range(g["ds"].min(), g["ds"].max(), freq=freq)
        g = g.set_index("ds").reindex(full)
        g["y"] = g["y"].interpolate("time").ffill().bfill()
        g["unique_id"] = uid
        out.append(g.rename_axis("ds").reset_index()[["unique_id", "ds", "y"]])
    return pd.concat(out, ignore_index=True)


def split_train_test(df: pd.DataFrame, h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Отложить последние h точек каждого ряда в тест."""
    df = df.sort_values(["unique_id", "ds"])
    test = df.groupby("unique_id").tail(h)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare_panel(
    raw_dir: str,
    regions: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Собрать tidy-панель из сырых CSV PJM (Datetime, <REGION>_MW)."""
    import os

    regions = regions or list(REGIONS)
    frames = []
    for r in regions:
        fname, col = REGIONS[r]
        raw = pd.read_csv(os.path.join(raw_dir, fname))
        raw["ds"] = pd.to_datetime(raw["Datetime"])
        frames.append(pd.DataFrame({"unique_id": r, "ds": raw["ds"], "y": raw[col].astype(float)}))
    panel = pd.concat(frames, ignore_index=True)
    panel = fill_time_gaps(panel, freq="h")
    if start:
        panel = panel[panel["ds"] >= start]
    if end:
        panel = panel[panel["ds"] <= end]
    # общий пересекающийся диапазон по всем рядам
    lo = panel.groupby("unique_id")["ds"].min().max()
    hi = panel.groupby("unique_id")["ds"].max().min()
    if lo > hi:
        raise ValueError(
            f"Нет общего диапазона дат по регионам после фильтрации "
            f"(поздний общий старт {lo} > ранний общий конец {hi})."
        )
    panel = panel[(panel["ds"] >= lo) & (panel["ds"] <= hi)]
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def load_prepared(path: str) -> pd.DataFrame:
    """Загрузить подготовленную панель (parquet или csv)."""
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, parse_dates=["ds"])
    return df.astype({"unique_id": "str"})
