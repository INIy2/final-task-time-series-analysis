"""Пакет для исследования временных рядов электропотребления."""
# ВАЖНО (Windows): нативная библиотека coreforecast (зависимость statsforecast/mlforecast)
# падает с access violation, если загружается ПОСЛЕ matplotlib. Разогреваем её здесь,
# при импорте пакета, до того как любой модуль (например, plots) импортирует matplotlib.
# Импорт best-effort: без coreforecast пакет всё равно частично работоспособен.
try:
    import coreforecast.exponentially_weighted  # noqa: F401  (Windows DLL load-order fix)
except Exception:
    pass

__all__ = ["data", "metrics", "features", "models", "backtest", "plots", "pipeline"]
