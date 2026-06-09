from tsforecast import features


def test_feature_config_shapes():
    cfg = features.feature_config(season=24, weekly=168)
    assert cfg["lags"] == [1, 24, 168]
    assert "date_features" in cfg
    assert "hour" in cfg["date_features"]
    # скользящие статистики настроены для сезонного и недельного лагов (новый API mlforecast 1.x)
    assert set(cfg["lag_transforms"]) == {24, 168}
    assert len(cfg["lag_transforms"][24]) == 2   # RollingMean + RollingStd на сезонном лаге
    assert len(cfg["lag_transforms"][168]) == 1  # RollingMean на недельном лаге


def test_make_mlforecast_fits_and_predicts(toy_panel):
    # toy_panel = 24*21 = 504 ч/ряд: покрывает разогрев max_lag(168) + окно RollingMean(168)
    from sklearn.linear_model import LinearRegression

    fcst = features.make_mlforecast([LinearRegression()], freq="h", season=24, weekly=168)
    fcst.fit(toy_panel)
    pred = fcst.predict(24)
    # прогноз на 24 часа вперёд по каждому из 2 рядов, без пропусков
    assert len(pred) == 24 * toy_panel["unique_id"].nunique()
    assert pred["LinearRegression"].isna().sum() == 0
