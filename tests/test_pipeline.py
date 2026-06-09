from tsforecast import pipeline


def test_pipeline_smoke(tmp_path, toy_panel):
    path = tmp_path / "panel.parquet"
    toy_panel.to_parquet(path, index=False)
    cfg = pipeline.PipelineConfig(data_path=str(path), h=24, n_windows=2,
                                  families=("baseline", "stat"), fast_dl=True)
    out = pipeline.run_pipeline(cfg)
    assert "metrics" in out and "cv_results" in out and "timings" in out
    assert len(out["metrics"]) > 0
    # таблица производительности: по модели есть время
    assert out["timings"]["seconds"].min() >= 0
