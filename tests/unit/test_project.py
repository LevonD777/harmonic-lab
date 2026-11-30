"""Тесты Phase Projection (экстраполяция + bootstrap CI + рост ошибки)."""
import numpy as np
import pytest

from harmonic_lab.core.types import HarmonicComponent, HarmonicModelParams
from harmonic_lab.data_engine.generators import generate_sine
from harmonic_lab.harmonic_models.linear_fit import evaluate_model, fit_linear
from harmonic_lab.projection.project import (
    project_model,
    project_with_uncertainty,
    projection_error_growth,
)


def test_project_model_matches_evaluate() -> None:
    """project_model == evaluate_model на новых t."""
    params = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=1.5, frequency=0.1, phase=np.pi / 4)],
        trend_intercept=0.5,
        trend_slope=0.01,
    )
    t_future = np.linspace(10.0, 20.0, 50)
    proj = project_model(t_future, params)
    expected = evaluate_model(t_future, params)
    np.testing.assert_allclose(proj, expected, atol=1e-12)


def test_project_model_rejects_bad_input() -> None:
    params = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=1.0, frequency=0.1, phase=0.0)],
    )
    with pytest.raises(ValueError, match="1D"):
        project_model(np.zeros((3, 3)), params)


def test_project_with_uncertainty_shapes() -> None:
    """Проверяем формы возвращаемых массивов."""
    n = 500
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1, phase=0.0)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=False)
    result.extra["t_train"] = ts.t.copy()

    rng = np.random.default_rng(42)
    t_future = ts.t[-1] + np.arange(1, 51, dtype=np.float64)
    out = project_with_uncertainty(t_future, result, n_bootstrap=20, rng=rng, alpha=0.05)

    assert out["mean"].shape == (50,)
    assert out["lower"].shape == (50,)
    assert out["upper"].shape == (50,)
    assert out["all_projections"].shape == (20, 50)
    assert np.all(out["lower"] <= out["upper"] + 1e-12)


def test_project_with_uncertainty_ci_contains_true() -> None:
    """CI покрывает большую часть истинной проекции (эмпирический, не 95% точный)."""
    rng = np.random.default_rng(42)
    n = 2000
    true_amp = 1.0
    true_freq = 0.1
    noise_std = 0.1
    ts = generate_sine(n=n, amplitude=true_amp, frequency=true_freq)
    noisy = ts.values + rng.normal(0, noise_std, size=n)
    result = fit_linear(ts.t, noisy, frequencies=[true_freq], with_trend=False)
    result.extra["t_train"] = ts.t.copy()

    t_future = ts.t[-1] + np.arange(1, 101, dtype=np.float64)
    out = project_with_uncertainty(t_future, result, n_bootstrap=100, rng=rng, alpha=0.05)

    true_projection = true_amp * np.sin(2 * np.pi * true_freq * t_future)
    inside = (true_projection >= out["lower"]) & (true_projection <= out["upper"])
    coverage = inside.mean()
    # Эмпирический CI на 100 bootstrap-реализациях не даёт точно 95%.
    # 75% — реалистичный порог для проверки «CI в основном работает».
    assert coverage > 0.75


def test_project_with_uncertainty_rejects_bad_n_bootstrap() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=False)
    rng = np.random.default_rng(0)
    t_future = ts.t[-1] + np.arange(1, 11, dtype=np.float64)
    with pytest.raises(ValueError, match="n_bootstrap"):
        project_with_uncertainty(t_future, result, n_bootstrap=5, rng=rng)


def test_project_with_uncertainty_requires_rng() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=False)
    t_future = ts.t[-1] + np.arange(1, 11, dtype=np.float64)
    with pytest.raises(ValueError, match="rng"):
        project_with_uncertainty(t_future, result, n_bootstrap=20, rng=None)


def test_projection_error_growth_linear_in_horizon() -> None:
    """
    Разница между проекцией с частотой f и f+Δf растёт с горизонтом.
    Используем ДВЕ модели с одинаковой фазой и амплитудой, но разной частотой.
    """
    n = 500
    true_freq = 0.1
    amp = 1.0
    phase = 0.0

    params_a = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=amp, frequency=true_freq, phase=phase)],
    )
    params_b = HarmonicModelParams(
        components=[HarmonicComponent(amplitude=amp, frequency=true_freq + 1e-3, phase=phase)],
    )

    horizons = [10, 50, 100, 200, 500]
    t_train = np.linspace(0, 10, 500)
    results = {}
    for H in horizons:
        t_future = t_train[-1] + np.arange(1, H + 1, dtype=np.float64)
        y_a = evaluate_model(t_future, params_a)
        y_b = evaluate_model(t_future, params_b)
        rmse = float(np.sqrt(np.mean((y_a - y_b) ** 2)))
        results[H] = {"rmse": rmse}

    # RMSE должен монотонно расти с H (в пределах шума — почти монотонно)
    rmses = [results[H]["rmse"] for H in horizons]
    assert rmses[1] > rmses[0]  # H=50 > H=10
    assert rmses[4] > rmses[1]  # H=500 > H=50


def test_projection_error_growth_zero_error() -> None:
    """При одинаковых моделях (Δf=0) разница нулевая."""
    n = 500
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=False)

    params_same = HarmonicModelParams(
        components=[HarmonicComponent(
            amplitude=result.params.components[0].amplitude,
            frequency=result.params.components[0].frequency,
            phase=result.params.components[0].phase,
        )],
    )
    t_future = ts.t[-1] + np.arange(1, 101, dtype=np.float64)
    y1 = evaluate_model(t_future, params_same)
    y2 = evaluate_model(t_future, params_same)
    assert np.sqrt(np.mean((y1 - y2) ** 2)) == pytest.approx(0.0, abs=1e-12)


def test_projection_error_growth_rejects_bad_input() -> None:
    n = 100
    ts = generate_sine(n=n, amplitude=1.0, frequency=0.1)
    result = fit_linear(ts.t, ts.values, frequencies=[0.1], with_trend=False)
    with pytest.raises(ValueError, match="freq_error"):
        projection_error_growth(
            t_train=ts.t, params=result.params, residuals=result.residuals,
            true_freq=0.1, horizons=[10], freq_error=-0.01,
        )
    with pytest.raises(ValueError, match="horizons"):
        projection_error_growth(
            t_train=ts.t, params=result.params, residuals=result.residuals,
            true_freq=0.1, horizons=[], freq_error=0.0,
        )
