from tsforecast import models


def test_registries_counts_and_names():
    assert len(models.baseline_models()) >= 2
    stat = models.statistical_models(season_length=24)
    assert len(stat) >= 5
    ml = models.ml_models()
    assert set(ml) >= {"LGBM", "XGB", "RF"}
    dl = models.dl_models(h=24, fast=True)
    names = {m.__class__.__name__ for m in dl}
    assert len(names) >= 3
