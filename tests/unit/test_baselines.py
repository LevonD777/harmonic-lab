"""Тесты baseline-прогнозов."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent, TimeSeries
from harmonic_lab.data_engine.generators import (
    generate_chirp,
    generate_multi_sine,
    generate_sine,
    generate_trend,
)
from harmonic_lab.validation.baselines import (
    mean_forecast,
    naive_forecast,
    oracle_forecast,
    rmse_oracle_vs_generated,
)


def test_naive_returns_last_value() -> None:
    y_train = np.array([1.0, 2.0, 3.0, 42.0])
    out = naive_forecast(y_train, horizon=5)
    np.testing.assert_array_equal(out, np.full(5, 42.0))


def test_naive_rejects_empty() -> None:
    with pytest.raises(ValueError, match="пуст"):
        naive_forecast(np.array([]), horizon=3)


def test_naive_rejects_bad_horizon() -> None:
    with pytest.raises(ValueError, match="horizon"):
        naive_forecast(np.array([1.0, 2.0]), horizon=0)


def test_mean_returns_mean() -> None:
    y_train = np.array([1.0, 2.0, 3.0, 4.0])
    out = mean_forecast(y_train, horizon=3)
    np.testing.assert_array_equal(out, np.full(3, 2.5))


def test_oracle_sine_exact() -> None:
    """Oracle для чистой синусоиды воспроизводит сигнал точно."""
    ts = generate_sine(n=100, amplitude=1.5, frequency=0.05, phase=0.3)
    y_oracle = oracle_forecast(ts.meta, ts.t)
    np.testing.assert_allclose(y_oracle, ts.values, atol=1e-10)


def test_oracle_multi_sine_exact() -> None:
    comps = [
        HarmonicComponent(amplitude=1.0, frequency=0.05, phase=0.0),
        HarmonicComponent(amplitude=0.5, frequency=0.12, phase=1.0),
    ]
    ts = generate_multi_sine(n=100, components=comps)
    y_oracle = oracle_forecast(ts.meta, ts.t)
    np.testing.assert_allclose(y_oracle, ts.values, atol=1e-10)


def test_oracle_chirp_exact() -> None:
    ts = generate_chirp(n=100, amplitude=1.0, f0=0.02, f1=0.10)
    y_oracle = oracle_forecast(ts.meta, ts.t)
    np.testing.assert_allclose(y_oracle, ts.values, atol=1e-10)


def test_oracle_trend_exact() -> None:
    ts = generate_trend(n=50, intercept=2.0, slope=0.3)
    y_oracle = oracle_forecast(ts.meta, ts.t)
    np.testing.assert_allclose(y_oracle, ts.values, atol=1e-10)


def test_oracle_rejects_white_noise() -> None:
    meta = {"kind": "white_noise", "mean": 0.0, "std": 1.0}
    with pytest.raises(ValueError, match="white_noise"):
        oracle_forecast(meta, np.array([0.0, 1.0, 2.0]))


def test_rmse_oracle_vs_generated_zero_for_clean_sine() -> None:
    ts = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    assert rmse_oracle_vs_generated(ts) < 1e-10


def test_rmse_oracle_rejects_noisy() -> None:
    ts = generate_sine(n=100, amplitude=1.0, frequency=0.05)
    ts.meta["noise_std"] = 0.1
    with pytest.raises(ValueError, match="зашумл"):
        rmse_oracle_vs_generated(ts)
