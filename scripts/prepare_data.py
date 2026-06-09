"""Разовая подготовка панели PJM -> data/prepared/. Запуск: python scripts/prepare_data.py"""
import os
import urllib.request
import pandas as pd
from tsforecast import data

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = os.path.join("data", "prepared")
# Публичное зеркало датасета robikscube/hourly-energy-consumption на GitHub
MIRROR_BASE = "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data"


def _all_raw_present() -> bool:
    return all(os.path.exists(os.path.join(RAW_DIR, f)) for f, _ in data.REGIONS.values())


def download_if_needed() -> str:
    """Обеспечить наличие сырых CSV PJM в data/raw/; вернуть путь к папке.

    Сначала пробуем kagglehub (если настроен Kaggle API-токен), иначе
    скачиваем нужные файлы с публичного GitHub-зеркала датасета.
    """
    if _all_raw_present():
        return RAW_DIR
    try:
        import kagglehub
        return kagglehub.dataset_download("robikscube/hourly-energy-consumption")
    except Exception:
        os.makedirs(RAW_DIR, exist_ok=True)
        for fname, _ in data.REGIONS.values():
            dst = os.path.join(RAW_DIR, fname)
            if not os.path.exists(dst):
                urllib.request.urlretrieve(f"{MIRROR_BASE}/{fname}", dst)
        return RAW_DIR


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_dir = download_if_needed()
    panel = data.prepare_panel(raw_dir, start="2013-01-01", end="2018-08-03")
    panel.to_parquet(os.path.join(OUT_DIR, "pjm_panel.parquet"), index=False)
    panel.to_csv(os.path.join(OUT_DIR, "pjm_panel.csv"), index=False)
    print(panel.groupby("unique_id")["ds"].agg(["min", "max", "count"]))


if __name__ == "__main__":
    main()
