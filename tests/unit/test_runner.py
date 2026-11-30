"""Тесты Experiment Manager (runner)."""
import numpy as np
import pandas as pd
import pytest

from harmonic_lab.experiments.runner import (
    ExperimentConfig,
    load_results,
    run_grid,
    run_single,
    save_results,
    summarize_by,
)


def test_experiment_config_validates_n() -> None:
    with pytest.raises(ValueError, match="n"):
        ExperimentConfig(scenario="clean_sine", n=5)


def test_experiment_config_validates_n_components() -> None:
    with pytest.raises(ValueError, match="n_components"):
        ExperimentConfig(scenario="clean_sine", n_components=0)


def test_experiment_config_validates_snr() -> None:
    with pytest.raises(ValueError, match="snr_db"):
        ExperimentConfig(scenario="clean_sine", snr_db=float("nan"))


def test_run_single_clean_sine() -> None:
    """На чистой синусоиде nonlinear_fit даёт RMSE ~0, MAE ~0."""
    cfg = ExperimentConfig(
        scenario="clean_sine", n=1024, snr_db=None, method="nonlinear_fit",
    )
    result = run_single(cfg)
    assert result["status"] == "ok"
    assert result["rmse"] < 1e-10
    assert result["mae"] < 1e-10
    # sMAPE на сигнале, пересекающем ноль, неинформативен (знаменатель ~0)
    # Поэтому проверяем только, что он конечен
    assert np.isfinite(result["smape"])


def test_run_single_mean_baseline_worse_than_model() -> None:
    cfg_model = ExperimentConfig(
        scenario="clean_sine", n=1024, snr_db=None, method="nonlinear_fit",
    )
    cfg_naive = ExperimentConfig(
        scenario="clean_sine", n=1024, snr_db=None, method="mean_baseline",
    )
    r_model = run_single(cfg_model)
    r_naive = run_single(cfg_naive)
    assert r_model["rmse"] < r_naive["rmse"]


def test_run_single_with_snr() -> None:
    cfg = ExperimentConfig(
        scenario="clean_sine", n=4096, snr_db=10.0, method="nonlinear_fit",
    )
    result = run_single(cfg)
    assert result["status"] == "ok"
    assert 0.1 < result["rmse"] < 0.5


def test_run_single_handles_errors() -> None:
    """Неизвестный сценарий → status=error, не падение."""
    cfg = ExperimentConfig(
        scenario="unknown_scenario", n=100, method="nonlinear_fit",
    )
    result = run_single(cfg)
    assert result["status"] == "error"
    assert "ValueError" in result["error"]


def test_run_grid_returns_dataframe() -> None:
    configs = [
        ExperimentConfig(scenario="clean_sine", n=512, method="mean_baseline"),
        ExperimentConfig(scenario="clean_sine", n=512, method="nonlinear_fit"),
    ]
    df = run_grid(configs)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    for col in ["scenario", "n", "snr_db", "method", "rmse", "status"]:
        assert col in df.columns


def test_run_grid_rejects_empty() -> None:
    with pytest.raises(ValueError, match="configs"):
        run_grid([])


def test_save_load_roundtrip(tmp_path) -> None:
    df = pd.DataFrame({
        "scenario": ["clean_sine"],
        "n": [1024],
        "rmse": [0.001],
        "status": ["ok"],
    })
    path = tmp_path / "results.parquet"
    save_results(df, path)
    loaded = load_results(path)
    assert len(loaded) == len(df)
    assert list(loaded.columns) == list(df.columns)
    assert loaded["rmse"].iloc[0] == pytest.approx(0.001)


def test_load_results_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="не найден"):
        load_results(tmp_path / "nonexistent.parquet")


def test_summarize_by() -> None:
    df = pd.DataFrame({
        "scenario": ["s1", "s1", "s2", "s2"],
        "snr_db": [10.0, 10.0, 20.0, 20.0],
        "rmse": [0.1, 0.3, 0.2, 0.4],
    })
    summary = summarize_by(df, by=["scenario", "snr_db"], metric="rmse")
    assert len(summary) == 2
    assert summary.loc[summary["scenario"] == "s1", "mean"].iloc[0] == pytest.approx(0.2)
    assert summary.loc[summary["scenario"] == "s2", "mean"].iloc[0] == pytest.approx(0.3)


def test_summarize_by_bad_columns() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="rmse"):
        summarize_by(df, by=["a"], metric="rmse")
    with pytest.raises(ValueError, match="b"):
        summarize_by(df.assign(rmse=[1, 2]), by=["b"], metric="rmse")
