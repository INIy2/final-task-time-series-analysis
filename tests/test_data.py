import pandas as pd
from tsforecast import data


def test_fill_time_gaps_inserts_missing_hours(toy_panel):
    # выбрасываем 3 часа из ряда A
    broken = toy_panel.drop(toy_panel.index[5:8]).reset_index(drop=True)
    filled = data.fill_time_gaps(broken, freq="h")
    a = filled[filled.unique_id == "A"]
    # сетка снова регулярная, без NaN
    assert a["ds"].diff().dropna().eq(pd.Timedelta("1h")).all()
    assert filled["y"].isna().sum() == 0


def test_split_train_test_holds_out_h(toy_panel):
    train, test = data.split_train_test(toy_panel, h=24)
    assert len(test) == 24 * toy_panel["unique_id"].nunique()
    # последняя точка train ровно перед первой точкой test для каждого ряда
    for uid in toy_panel["unique_id"].unique():
        assert train[train.unique_id == uid]["ds"].max() < test[test.unique_id == uid]["ds"].min()
