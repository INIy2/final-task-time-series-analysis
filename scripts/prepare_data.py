"""Разовая подготовка панели PJM -> data/prepared/. Запуск: python scripts/prepare_data.py"""
import os
import pathlib
import sys
import urllib.request
import pandas as pd
from tsforecast import data

# Пути привязаны к расположению скрипта, а не к текущей директории запуска.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = str(_REPO_ROOT / "data" / "raw")
OUT_DIR = str(_REPO_ROOT / "data" / "prepared")
# Публичное GitHub-зеркало датасета robikscube/hourly-energy-consumption:
# выбрано как общедоступный источник без Kaggle-авторизации (удобно и для Colab).
MIRROR_BASE = "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data"


def _all_raw_present() -> bool:
    return all(os.path.exists(os.path.join(RAW_DIR, f)) for f, _ in data.REGIONS.values())


def _download_from_mirror() -> None:
    """Скачать недостающие сырые CSV с GitHub-зеркала (атомарно: .tmp -> rename)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    for fname, _ in data.REGIONS.values():
        dst = os.path.join(RAW_DIR, fname)
        if os.path.exists(dst):
            continue
        url = f"{MIRROR_BASE}/{fname}"
        tmp = dst + ".tmp"
        print(f"[prepare_data] Скачиваю {url} ...", file=sys.stderr)
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise


def download_if_needed() -> str:
    """Обеспечить наличие сырых CSV PJM в data/raw/; вернуть путь к папке.

    Сначала пробуем kagglehub (если настроен Kaggle API-токен), при его
    недоступности — скачиваем нужные файлы с публичного GitHub-зеркала.
    """
    if _all_raw_present():
        return RAW_DIR
    try:
        import kagglehub
        return kagglehub.dataset_download("robikscube/hourly-energy-consumption")
    except Exception as exc:
        print(f"[prepare_data] kagglehub недоступен ({exc}); переключаюсь на GitHub-зеркало.",
              file=sys.stderr)
    _download_from_mirror()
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
