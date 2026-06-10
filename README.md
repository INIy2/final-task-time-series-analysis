# Прогнозирование почасового электропотребления (PJM)

Итоговое задание по дисциплине **«Анализ временных рядов»**.

Глобальный day-ahead прогноз (горизонт **h = 24 ч**) по панели почасовой электрической
нагрузки шести регионов PJM (AEP, COMED, DAYTON, DOM, DUQ, PJME). Сравниваются базовые,
статистические, ML- и DL-модели на едином скользящем бэктесте с точечными и интервальными
метриками и статистической проверкой значимости.

📊 **Отчёт-сайт:** https://iniy2.github.io/final-task-time-series-analysis/ — полный аналитический отчёт с таблицами и графиками.

## Краткие результаты

Единый рейтинг 13 моделей (бэктест `n_windows=5`, история 120 дней/ряд, среднее по 6 рядам, метрика **MASE**):

| Место | Модель | Семейство | MASE |
|---|---|---|---|
| 1 | **MSTL** | статистическая | **0.513** |
| 2 | RandomForest | ML (глобальная) | 0.560 |
| 3 | NBEATS | DL (FAST, черновой) | 0.633 |
| 4 | LightGBM | ML (глобальная) | 0.641 |
| 5 | AutoTheta | статистическая | 0.643 |

Лучшая модель — **MSTL** (двойная сезонность 24/168), но по тесту **Diebold–Mariano** её отрыв
от сильной группы (RF/NBEATS/LGBM/AutoTheta) статистически **незначим** (p > 0.05) — модели
сопоставимы. Подробности и оговорки (DL — черновой FAST-режим на CPU, TFT и финальный прогон на GPU/Colab) — в [отчёте](docs/index.md).

## Структура проекта

```
src/tsforecast/      пакет: data, features, models, backtest, metrics, plots, pipeline
scripts/             prepare_data.py — сборка панели PJM
notebooks/           01_eda, 02_statistical, 03_ml_dl, 04_pipeline
tests/               pytest-сьют (14 тестов)
docs/                index.md (отчёт-сайт GitHub Pages) + figures/
reports/figures/     графики EDA, прогнозов, остатков, таймингов
data/prepared/       подготовленная панель pjm_panel.parquet / .csv
```

## Запуск

```bash
pip install -e .            # установка пакета и зависимостей
python scripts/prepare_data.py   # (опционально) пересобрать панель в data/prepared/
pytest -q                   # тесты — 14 passed
```

Затем ноутбуки `notebooks/01_eda` … `04_pipeline` (Jupyter). Подготовленная выборка уже
в репозитории (`data/prepared/pjm_panel.parquet`), поэтому шаг `prepare_data.py` не обязателен.

> **Windows:** в первой ячейке ноутбука импортируйте `tsforecast` РАНЬШЕ `matplotlib`
> (нативная библиотека coreforecast конфликтует при обратном порядке загрузки).
> **DL на CPU:** TFT неподъёмен (~908 c/окно) — локально используются NHITS/NBEATS/DLinear
> в FAST-режиме; полноценный прогон (`max_steps=500`, с TFT) — на GPU/Colab.

## Данные

PJM Hourly Energy Consumption, 6 регионов, почасовая нагрузка (МВт), 2013-01-01 → 2018-08-03
(48 961 наблюдение на регион, 293 766 всего). Источник — зеркало
[panambY/Hourly_Energy_Consumption](https://github.com/panambY/Hourly_Energy_Consumption).
