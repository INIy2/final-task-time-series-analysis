import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_panel():
    """Маленькая синтетическая панель: 2 ряда по 21 дню почасовых данных."""
    rng = pd.date_range("2020-01-01", periods=24 * 21, freq="h")
    frames = []
    for i, uid in enumerate(["A", "B"]):
        t = np.arange(len(rng))
        daily = 10 * np.sin(2 * np.pi * t / 24)
        weekly = 5 * np.sin(2 * np.pi * t / (24 * 7))
        y = 100 + 20 * i + daily + weekly + np.cos(t / 50)
        frames.append(pd.DataFrame({"unique_id": uid, "ds": rng, "y": y}))
    return pd.concat(frames, ignore_index=True)
