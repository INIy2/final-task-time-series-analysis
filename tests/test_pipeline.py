from tsforecast import pipeline


def test_pipeline_smoke(tmp_path, toy_panel):
    path = tmp_path / "panel.parquet"
    toy_panel.to_parquet(path, index=False)
    cfg = pipeline.PipelineConfig(data_path=str(path), h=24, n_windows=2,
                                  families=("baseline", "stat"), fast_dl=True)
    out = pipeline.run_pipeline(cfg)
    assert "metrics" in out and "cv_results" in out and "timings" in out
    assert len(out["metrics"]) > 0
    # таблица производительности: по строке на каждое запрошенное семейство, все отработали
    assert out["timings"]["family"].tolist() == ["baseline", "stat"]
    assert out["timings"]["ok"].all()
    assert out["timings"]["seconds"].min() >= 0
    # model_cols — только точечные прогнозы, без интервальных колонок -lo-/-hi-
    assert out["model_cols"]
    assert not any("-lo-" in c or "-hi-" in c for c in out["model_cols"])
    assert all(c in out["cv_results"].columns for c in out["model_cols"])
